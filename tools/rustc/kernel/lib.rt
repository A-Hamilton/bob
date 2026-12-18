// The kernel without its contracts, so rustc can build Bob while no Rattle compiler is at hand.
// Only rustc reads this file. Keep it in step with kernel/src/lib.rt, which is the one that is proved.

pub fn pack(a: u32, b: u32) -> u64 {
    (a as u64) * 4294967296 + (b as u64)
}

pub fn flip(edge: u64) -> u64 {
    (edge % 4294967296) * 4294967296 + edge / 4294967296
}

pub fn edges(tris: &[[u32; 3]]) -> Vec<u64> {
    let mut out = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        out.push(pack(t[0], t[1]));
        out.push(pack(t[1], t[2]));
        out.push(pack(t[2], t[0]));
    }
    out
}

pub fn in_range(tris: &[[u32; 3]], vertex_count: u32) -> bool {
    tris.iter().all(|t| t[0] < vertex_count && t[1] < vertex_count && t[2] < vertex_count)
}

fn contains(sorted: &[u64], key: u64) -> bool {
    match sorted.binary_search(&key) {
        Ok(at) => sorted[at] == key,
        Err(_) => false,
    }
}

pub fn is_closed(tris: &[[u32; 3]], vertex_count: u32) -> bool {
    if !in_range(tris, vertex_count) {
        return false;
    }
    let mut keys = edges(tris);
    keys.sort_unstable();
    let mut i = 1;
    while i < keys.len() {
        if keys[i - 1] == keys[i] {
            return false;
        }
        i += 1;
    }
    for &k in &keys {
        let back = flip(k);
        if back == k || !contains(&keys, back) {
            return false;
        }
    }
    true
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn pad(bytes: &mut Vec<u8>, fill: u8) {
    while bytes.len() % 4 != 0 {
        bytes.push(fill);
    }
}

pub fn glb(mut json: Vec<u8>, mut bin: Vec<u8>) -> Option<Vec<u8>> {
    if json.len() > 4000000000 || bin.len() > 4000000000 {
        return None;
    }
    pad(&mut json, 32);
    pad(&mut bin, 0);
    let total = 12 + 8 + json.len() + 8 + bin.len();
    if total > 4294967295 {
        return None;
    }
    let mut out = Vec::with_capacity(total);
    push_u32(&mut out, 0x46546C67);
    push_u32(&mut out, 2);
    push_u32(&mut out, total as u32);
    push_u32(&mut out, json.len() as u32);
    push_u32(&mut out, 0x4E4F534A);
    out.extend_from_slice(&json);
    push_u32(&mut out, bin.len() as u32);
    push_u32(&mut out, 0x004E4942);
    out.extend_from_slice(&bin);
    Some(out)
}
