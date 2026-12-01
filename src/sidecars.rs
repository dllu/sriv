use crate::geometry::{srgba, Rgba};
use crate::image_io::is_raw_extension;
use crossbeam_channel::{bounded, select, Receiver};
use notify::{
    Config, Event, EventKindMask, RecommendedWatcher, RecursiveMode, Watcher, WatcherKind,
};
use std::collections::{HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SidecarBadge {
    suffix: String,
    pub label: String,
    pub color: Rgba,
}

impl SidecarBadge {
    pub fn from_config(value: Option<&toml::Value>) -> Vec<Self> {
        let default = || {
            vec![Self {
                suffix: ".xmp".into(),
                label: "XMP".into(),
                color: srgba(1.0, 0.0, 0.0, 0.85),
            }]
        };
        let Some(value) = value else { return default() };
        let Some(entries) = value.as_array() else {
            eprintln!("Expected sidecar_badges to be an array of suffix/color pairs");
            return default();
        };
        let mut badges = Vec::<Self>::new();
        for (i, entry) in entries.iter().enumerate() {
            let suffix = entry.get("suffix").and_then(toml::Value::as_str);
            let color = entry
                .get("color")
                .and_then(toml::Value::as_str)
                .and_then(hex_color);
            let Some((suffix, color)) = suffix.zip(color).filter(|(s, _)| {
                !s.is_empty() && !s.contains(['/', '\\']) && !s.chars().any(char::is_control)
            }) else {
                eprintln!(
                    "Ignoring sidecar_badges[{i}]: expected a filename suffix and a #RRGGBB color"
                );
                continue;
            };
            if badges.iter().any(|b| b.suffix.eq_ignore_ascii_case(suffix)) {
                eprintln!("Ignoring duplicate sidecar suffix {suffix:?}");
                continue;
            }
            badges.push(Self {
                suffix: suffix.into(),
                label: suffix
                    .strip_prefix('.')
                    .filter(|s| !s.is_empty())
                    .unwrap_or(suffix)
                    .to_uppercase(),
                color,
            });
        }
        badges
    }

    fn base<'a>(&self, name: &'a [u8]) -> Option<&'a [u8]> {
        let (base, suffix) = name.split_at(name.len().checked_sub(self.suffix.len())?);
        suffix
            .eq_ignore_ascii_case(self.suffix.as_bytes())
            .then_some(base)
    }
}

fn hex_color(text: &str) -> Option<Rgba> {
    let hex = text.strip_prefix('#')?;
    if hex.len() != 6 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let rgb = u32::from_str_radix(hex, 16).ok()?;
    let channel = |shift: u32| ((rgb >> shift) & 255) as f32 / 255.0;
    Some(srgba(channel(16), channel(8), channel(0), 0.85))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BadgeChange {
    image: usize,
    badge: usize,
    present: bool,
}

impl BadgeChange {
    pub fn apply(self, thumbnails: &mut [Vec<usize>]) {
        let badges = &mut thumbnails[self.image];
        match (badges.binary_search(&self.badge), self.present) {
            (Err(position), true) => badges.insert(position, self.badge),
            (Ok(position), false) => {
                badges.remove(position);
            }
            _ => {}
        }
    }
}

type BadgeFiles = HashMap<(usize, usize), HashSet<OsString>>;

#[derive(Default)]
struct Directory {
    by_stem: HashMap<Vec<u8>, Vec<usize>>,
    // Several filenames can contribute to the same badge, e.g. a.xmp and a.RAF.xmp.
    active: BadgeFiles,
}

impl Directory {
    fn matches(
        &self,
        name: &OsStr,
        rules: &[SidecarBadge],
        images: &[PathBuf],
    ) -> Vec<(usize, usize)> {
        let mut matches = Vec::new();
        for (badge, rule) in rules.iter().enumerate() {
            let Some(base) = rule.base(name.as_encoded_bytes()) else {
                continue;
            };
            for &i in self.by_stem.get(base).into_iter().flatten() {
                if images[i].file_name() != Some(name) {
                    matches.push((i, badge));
                }
            }
            // A suffix can also follow the complete image name or a RAW extension.
            let Some(dot) = base.iter().rposition(|&b| b == b'.').filter(|&i| i > 0) else {
                continue;
            };
            let raw = is_raw_extension(&base[dot + 1..]);
            for &i in self.by_stem.get(&base[..dot]).into_iter().flatten() {
                let image = images[i].file_name().unwrap();
                if image != name && (raw || image.as_encoded_bytes() == base) {
                    matches.push((i, badge));
                }
            }
        }
        matches
    }

    fn scan_files(
        &self,
        path: &Path,
        rules: &[SidecarBadge],
        images: &[PathBuf],
    ) -> io::Result<BadgeFiles> {
        let mut found = BadgeFiles::new();
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let name = entry.file_name();
            let pairs = self.matches(&name, rules, images);
            if pairs.is_empty() {
                continue;
            }
            let kind = match entry.file_type() {
                Ok(kind) => kind,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => return Err(e),
            };
            if kind.is_file() || (kind.is_symlink() && entry.path().is_file()) {
                for key in pairs {
                    found.entry(key).or_default().insert(name.clone());
                }
            }
        }
        Ok(found)
    }

    fn scan(
        &mut self,
        path: &Path,
        rules: &[SidecarBadge],
        images: &[PathBuf],
        changes: &mut Vec<BadgeChange>,
    ) {
        let found = match self.scan_files(path, rules, images) {
            Ok(files) => files,
            Err(e) if e.kind() == io::ErrorKind::NotFound => BadgeFiles::new(),
            Err(e) => {
                eprintln!("Cannot scan {} for sidecars: {e}", path.display());
                return;
            }
        };
        for (set, other, present) in [(&found, &self.active, true), (&self.active, &found, false)] {
            changes.extend(set.keys().filter(|key| !other.contains_key(key)).map(
                |&(image, badge)| BadgeChange {
                    image,
                    badge,
                    present,
                },
            ));
        }
        self.active = found;
    }

    fn refresh(
        &mut self,
        path: &Path,
        rules: &[SidecarBadge],
        images: &[PathBuf],
        changes: &mut Vec<BadgeChange>,
    ) {
        let Some(name) = path.file_name() else { return };
        let pairs = self.matches(name, rules, images);
        if pairs.is_empty() {
            return;
        }
        let present = match path.metadata() {
            Ok(metadata) => metadata.is_file(),
            Err(e) if e.kind() == io::ErrorKind::NotFound => false,
            Err(e) => {
                eprintln!("Cannot check sidecar {}: {e}", path.display());
                return;
            }
        };
        for key @ (image, badge) in pairs {
            let changed = if present {
                let files = self.active.entry(key).or_default();
                files.insert(name.to_owned()) && files.len() == 1
            } else if let Some(files) = self.active.get_mut(&key) {
                if files.remove(name) && files.is_empty() {
                    self.active.remove(&key);
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if changed {
                changes.push(BadgeChange {
                    image,
                    badge,
                    present,
                });
            }
        }
    }
}

#[derive(Default)]
struct Pending {
    rescan: bool,
    paths: HashSet<PathBuf>,
}

impl Pending {
    fn record(
        &mut self,
        event: notify::Result<Event>,
        rules: &[SidecarBadge],
        directories: &HashSet<PathBuf>,
    ) -> bool {
        match event {
            Ok(event) if event.need_rescan() => self.rescan = true,
            Ok(event) => {
                let before = self.paths.len();
                self.paths.extend(event.paths.into_iter().filter(|path| {
                    directories.contains(path)
                        || path.file_name().is_some_and(|name| {
                            rules
                                .iter()
                                .any(|rule| rule.base(name.as_encoded_bytes()).is_some())
                        })
                }));
                if before == self.paths.len() {
                    return false;
                }
                // Bound the backlog even if a disk stalls in the middle of a refresh.
                self.rescan |= self.paths.len() > 4096;
            }
            Err(error) => {
                eprintln!("Sidecar watcher: {error}");
                self.rescan = true;
            }
        }
        if self.rescan {
            self.paths.clear();
        }
        true
    }
}

pub(crate) fn watch(
    images: &[PathBuf],
    rules: &[SidecarBadge],
    stop: Receiver<()>,
    mut publish: impl FnMut(Vec<BadgeChange>) -> bool,
) {
    if images.is_empty() || rules.is_empty() {
        return;
    }
    let mut directories = HashMap::<&Path, Directory>::new();
    for (i, path) in images.iter().enumerate() {
        if let (Some(parent), Some(stem)) = (path.parent(), path.file_stem()) {
            directories
                .entry(parent)
                .or_default()
                .by_stem
                .entry(stem.as_encoded_bytes().to_vec())
                .or_default()
                .push(i);
        }
    }

    let (wake, events) = bounded(1);
    let pending = Arc::new(Mutex::new(Pending::default()));
    let inbox = Arc::clone(&pending);
    let mut watcher = if RecommendedWatcher::kind() == WatcherKind::PollWatcher {
        None
    } else {
        let rules = rules.to_vec();
        let roots = directories.keys().map(|p| p.to_path_buf()).collect();
        let kinds = EventKindMask::CREATE | EventKindMask::REMOVE | EventKindMask::MODIFY_NAME;
        RecommendedWatcher::new(
            move |event| {
                if inbox.lock().unwrap().record(event, &rules, &roots) {
                    let _ = wake.try_send(());
                }
            },
            Config::default().with_event_kinds(kinds),
        )
        .inspect_err(|e| eprintln!("Could not start sidecar watcher: {e}"))
        .ok()
    };

    for (&path, dir) in &mut directories {
        if stop.try_recv() != Err(crossbeam_channel::TryRecvError::Empty) {
            return;
        }
        // Register before enumerating so a change during the initial scan is queued.
        if let Some(watcher) = &mut watcher {
            if let Err(e) = watcher.watch(path, RecursiveMode::NonRecursive) {
                eprintln!("Cannot watch {} for sidecars: {e}", path.display());
            }
        }
        let mut changes = Vec::new();
        dir.scan(path, rules, images, &mut changes);
        if !changes.is_empty() && !publish(changes) {
            return;
        }
    }

    while watcher.is_some() {
        select! {
            recv(stop) -> _ => return,
            recv(events) -> event => if event.is_err() { return; },
        }
        // Coalesce a burst (including both ends of a rename) before touching the disk.
        if stop.recv_timeout(Duration::from_millis(100))
            != Err(crossbeam_channel::RecvTimeoutError::Timeout)
        {
            return;
        }
        let batch = std::mem::take(&mut *pending.lock().unwrap());
        let mut changes = Vec::new();
        if batch.rescan {
            for (&path, dir) in &mut directories {
                dir.scan(path, rules, images, &mut changes);
            }
        } else {
            for path in batch.paths {
                if let Some(dir) = directories.get_mut(path.as_path()) {
                    dir.scan(&path, rules, images, &mut changes);
                } else if let Some(dir) = path.parent().and_then(|p| directories.get_mut(p)) {
                    dir.refresh(&path, rules, images, &mut changes);
                }
            }
        }
        if !changes.is_empty() && !publish(changes) {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_keeps_valid_rules_in_order_and_supports_an_empty_list() {
        assert_eq!(SidecarBadge::from_config(None)[0].label, "XMP");
        let config: toml::Value = r##"
            disabled = []
            badges = [
                { suffix = ".rawpuppy.xmp", color = "#10a0Ff" },
                { suffix = ".bad", color = "#f蓝" },
                { suffix = "", color = "#abcdef" },
                { suffix = "../outside", color = "#abcdef" },
                { suffix = ".RAWPUPPY.XMP", color = "#eeeeee" },
                { suffix = "_edited", color = "#000000" },
            ]
        "##
        .parse()
        .unwrap();
        assert!(SidecarBadge::from_config(config.get("disabled")).is_empty());
        let rules = SidecarBadge::from_config(config.get("badges"));
        assert_eq!(rules.len(), 2);
        assert_eq!(rules[0].label, "RAWPUPPY.XMP");
        assert_eq!(
            rules[0].color,
            srgba(16.0 / 255.0, 160.0 / 255.0, 1.0, 0.85)
        );
        assert_eq!(rules[1].base(b"photo_EDITED"), Some(b"photo".as_slice()));
    }
}
