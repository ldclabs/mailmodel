//! Shared deterministic training utilities for `mailmodel train` and `mailmodel train-category`.

use mail_model::each_message;
use std::{collections::HashSet, error::Error, path::Path, sync::Mutex};

pub const READERS: usize = 5;

#[derive(Clone, Copy)]
pub struct AdaWeight {
    pub value: f32,
    pub squares: f32,
}

impl AdaWeight {
    pub const fn new(squares: f32) -> Self {
        Self {
            value: 0.0,
            squares,
        }
    }

    pub fn learn_with_lr(&mut self, gradient: f32, lr: f32) {
        self.squares += gradient * gradient;
        self.value -= lr / self.squares.sqrt() * gradient;
    }

    pub fn learn_l1(&mut self, gradient: f32, lr: f32, l1: f32) {
        self.squares += gradient * gradient;
        let step = lr / self.squares.sqrt();
        let next = self.value - step * gradient;
        let thresh = step * l1;
        self.value = if next > thresh {
            next - thresh
        } else if next < -thresh {
            next + thresh
        } else {
            0.0
        };
    }
}

pub fn parse_ignored_words(val: &str, out: &mut HashSet<String>) {
    for word in val.split(',') {
        let clean = word.trim().to_lowercase();
        if !clean.is_empty() {
            out.insert(clean.clone());
            for part in clean.split('.') {
                if !part.is_empty() {
                    out.insert(part.to_owned());
                }
            }
        }
    }
}

pub fn normalize_subject_digits(subject: &str) -> String {
    subject
        .chars()
        .map(|c| {
            if c.is_numeric() {
                '0'
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect()
}

pub fn shuffle(order: &mut [usize], random: &mut u64) {
    for i in (1..order.len()).rev() {
        *random ^= *random << 13;
        *random ^= *random >> 7;
        *random ^= *random << 17;
        order.swap(i, (*random % (i as u64 + 1)) as usize);
    }
}

/// Read all messages across `sources` in parallel while returning items in exact source order.
pub fn read_parallel<Src, Item, P, F>(
    sources: &[Src],
    path_of: P,
    parse_msg: F,
) -> Result<Vec<Item>, Box<dyn Error>>
where
    Src: Sync,
    Item: Send,
    P: Fn(&Src) -> &Path + Sync,
    F: Fn(usize, &Src, &[u8]) -> Option<Item> + Sync,
{
    let next = Mutex::new(sources.iter().enumerate());
    let found: Vec<Result<Vec<Item>, String>> = sources.iter().map(|_| Ok(Vec::new())).collect();
    let found = Mutex::new(found);
    std::thread::scope(|scope| {
        for _ in 0..READERS {
            scope.spawn(|| {
                loop {
                    let Some((index, source)) = next.lock().unwrap().next() else {
                        return;
                    };
                    let path = path_of(source);
                    let mut out = Vec::new();
                    let done = each_message(path, &mut |_, raw| {
                        if let Some(item) = parse_msg(index, source, raw) {
                            out.push(item);
                        }
                    });
                    found.lock().unwrap()[index] = done
                        .map(|()| out)
                        .map_err(|err| format!("{}: {err}", path.display()));
                }
            });
        }
    });
    let mut all = Vec::new();
    for (res, src) in found
        .into_inner()
        .map_err(|_| "reader thread panicked")?
        .into_iter()
        .zip(sources)
    {
        let items = res?;
        println!("{}: {}", path_of(src).display(), items.len());
        all.extend(items);
    }
    Ok(all)
}
