// Small linear-algebra kit: 3-vectors and 4x4 affine transforms.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct V3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

pub fn v3(x: f64, y: f64, z: f64) -> V3 {
    V3 { x, y, z }
}

impl V3 {
    pub fn zero() -> V3 {
        v3(0.0, 0.0, 0.0)
    }
    pub fn splat(a: f64) -> V3 {
        v3(a, a, a)
    }
    pub fn add(self, o: V3) -> V3 {
        v3(self.x + o.x, self.y + o.y, self.z + o.z)
    }
    pub fn sub(self, o: V3) -> V3 {
        v3(self.x - o.x, self.y - o.y, self.z - o.z)
    }
    pub fn mul(self, s: f64) -> V3 {
        v3(self.x * s, self.y * s, self.z * s)
    }
    pub fn hadamard(self, o: V3) -> V3 {
        v3(self.x * o.x, self.y * o.y, self.z * o.z)
    }
    pub fn neg(self) -> V3 {
        v3(-self.x, -self.y, -self.z)
    }
    pub fn dot(self, o: V3) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: V3) -> V3 {
        v3(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn len2(self) -> f64 {
        self.dot(self)
    }
    pub fn len(self) -> f64 {
        self.len2().sqrt()
    }
    pub fn norm(self) -> V3 {
        let l = self.len();
        if l > 1e-300 {
            self.mul(1.0 / l)
        } else {
            v3(0.0, 0.0, 1.0)
        }
    }
    pub fn lerp(self, o: V3, t: f64) -> V3 {
        self.add(o.sub(self).mul(t))
    }
    pub fn min(self, o: V3) -> V3 {
        v3(fmin(self.x, o.x), fmin(self.y, o.y), fmin(self.z, o.z))
    }
    pub fn max(self, o: V3) -> V3 {
        v3(fmax(self.x, o.x), fmax(self.y, o.y), fmax(self.z, o.z))
    }
    pub fn axis(self, a: usize) -> f64 {
        if a == 0 {
            self.x
        } else if a == 1 {
            self.y
        } else {
            self.z
        }
    }
    pub fn max_comp(self) -> f64 {
        fmax(self.x, fmax(self.y, self.z))
    }
    pub fn lum(self) -> f64 {
        0.2126 * self.x + 0.7152 * self.y + 0.0722 * self.z
    }
}

pub fn fmin(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}
pub fn fmax(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}
pub fn clamp(a: f64, lo: f64, hi: f64) -> f64 {
    fmin(fmax(a, lo), hi)
}

pub const PI: f64 = 3.141592653589793;

pub fn deg(a: f64) -> f64 {
    a * PI / 180.0
}

/// Any unit vector perpendicular to n.
pub fn perp(n: V3) -> V3 {
    if n.x.abs() < 0.9 {
        n.cross(v3(1.0, 0.0, 0.0)).norm()
    } else {
        n.cross(v3(0.0, 1.0, 0.0)).norm()
    }
}

/// Row-major 3x4 affine matrix.
#[derive(Clone, Copy, Debug)]
pub struct Mat {
    pub m: [f64; 12],
}

impl Mat {
    pub fn ident() -> Mat {
        Mat { m: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] }
    }
    pub fn translate(t: V3) -> Mat {
        Mat { m: [1.0, 0.0, 0.0, t.x, 0.0, 1.0, 0.0, t.y, 0.0, 0.0, 1.0, t.z] }
    }
    pub fn scale(s: V3) -> Mat {
        Mat { m: [s.x, 0.0, 0.0, 0.0, 0.0, s.y, 0.0, 0.0, 0.0, 0.0, s.z, 0.0] }
    }
    pub fn rot_x(a: f64) -> Mat {
        let (s, c) = (a.sin(), a.cos());
        Mat { m: [1.0, 0.0, 0.0, 0.0, 0.0, c, -s, 0.0, 0.0, s, c, 0.0] }
    }
    pub fn rot_y(a: f64) -> Mat {
        let (s, c) = (a.sin(), a.cos());
        Mat { m: [c, 0.0, s, 0.0, 0.0, 1.0, 0.0, 0.0, -s, 0.0, c, 0.0] }
    }
    pub fn rot_z(a: f64) -> Mat {
        let (s, c) = (a.sin(), a.cos());
        Mat { m: [c, -s, 0.0, 0.0, s, c, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] }
    }
    /// Euler XYZ in degrees (x applied first), like Blender's default.
    pub fn euler_deg(r: V3) -> Mat {
        Mat::rot_z(deg(r.z)).mul(&Mat::rot_y(deg(r.y)).mul(&Mat::rot_x(deg(r.x))))
    }
    pub fn mul(&self, o: &Mat) -> Mat {
        let a = &self.m;
        let b = &o.m;
        let mut r = [0.0f64; 12];
        let mut i = 0;
        while i < 3 {
            let mut j = 0;
            while j < 4 {
                let mut s = a[i * 4] * b[j] + a[i * 4 + 1] * b[4 + j] + a[i * 4 + 2] * b[8 + j];
                if j == 3 {
                    s += a[i * 4 + 3];
                }
                r[i * 4 + j] = s;
                j += 1;
            }
            i += 1;
        }
        Mat { m: r }
    }
    pub fn point(&self, p: V3) -> V3 {
        let m = &self.m;
        v3(
            m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
            m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
            m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11],
        )
    }
    pub fn vector(&self, p: V3) -> V3 {
        let m = &self.m;
        v3(
            m[0] * p.x + m[1] * p.y + m[2] * p.z,
            m[4] * p.x + m[5] * p.y + m[6] * p.z,
            m[8] * p.x + m[9] * p.y + m[10] * p.z,
        )
    }
    pub fn det(&self) -> f64 {
        let m = &self.m;
        m[0] * (m[5] * m[10] - m[6] * m[9]) - m[1] * (m[4] * m[10] - m[6] * m[8])
            + m[2] * (m[4] * m[9] - m[5] * m[8])
    }
}

/// Small deterministic RNG (PCG32).
#[derive(Clone, Copy)]
pub struct Rng {
    state: u64,
    inc: u64,
}

impl Rng {
    pub fn new(seed: u64, stream: u64) -> Rng {
        let mut r = Rng { state: 0, inc: (stream << 1) | 1 };
        r.next_u32();
        r.state = r.state.wrapping_add(seed);
        r.next_u32();
        r
    }
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(6364136223846793005).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        if rot == 0 {
            xorshifted
        } else {
            (xorshifted >> rot) | (xorshifted << (32 - rot))
        }
    }
    pub fn f(&mut self) -> f64 {
        (self.next_u32() as f64) * (1.0 / 4294967296.0)
    }
}

/// Order-preserving u64 key for an f64 (-0.0 and 0.0 map to the same key).
pub fn fkey(x: f64) -> u64 {
    let b = (x + 0.0).to_bits();
    if b >> 63 == 1 {
        !b
    } else {
        b | (1u64 << 63)
    }
}

/// Pack an ordered pair of u32 into one sortable u64 key.
pub fn pkey(a: u32, b: u32) -> u64 {
    ((a as u64) << 32) | b as u64
}

/// Stable sort permutation: the indices of `keys` in ascending key order.
/// Insertion sort for short lists, LSD radix sort (skipping constant bytes)
/// otherwise; no generic sort instantiations, which keeps the binary small.
pub fn sort_order(keys: &Vec<u64>) -> Vec<usize> {
    let n = keys.len();
    let mut idx: Vec<usize> = Vec::with_capacity(n);
    let mut i = 0;
    while i < n {
        idx.push(i);
        i += 1;
    }
    if n <= 24 {
        let mut i = 1;
        while i < n {
            let x = idx[i];
            let kx = keys[x];
            let mut j = i;
            while j > 0 && keys[idx[j - 1]] > kx {
                idx[j] = idx[j - 1];
                j -= 1;
            }
            idx[j] = x;
            i += 1;
        }
        return idx;
    }
    let mut diff = 0u64;
    for k in keys {
        diff |= *k ^ keys[0];
    }
    let mut kk: Vec<u64> = keys.clone();
    let mut kt: Vec<u64> = vec![0; n];
    let mut it: Vec<usize> = vec![0; n];
    let mut count = [0usize; 256];
    let mut sh = 0;
    while sh < 64 {
        if (diff >> sh) & 255 != 0 {
            let mut c = 0;
            while c < 256 {
                count[c] = 0;
                c += 1;
            }
            for k in &kk {
                count[((*k >> sh) & 255) as usize] += 1;
            }
            let mut sum = 0;
            let mut c = 0;
            while c < 256 {
                let t = count[c];
                count[c] = sum;
                sum += t;
                c += 1;
            }
            let mut i = 0;
            while i < n {
                let k = kk[i];
                let d = ((k >> sh) & 255) as usize;
                let p = count[d];
                count[d] = p + 1;
                kt[p] = k;
                it[p] = idx[i];
                i += 1;
            }
            std::mem::swap(&mut kk, &mut kt);
            std::mem::swap(&mut idx, &mut it);
        }
        sh += 8;
    }
    idx
}

/// Sort and dedup u64 keys in place.
pub fn sort_dedup(v: &mut Vec<u64>) {
    let ord = sort_order(v);
    let mut w: Vec<u64> = Vec::with_capacity(v.len());
    for i in &ord {
        let k = v[*i];
        if w.is_empty() || *w.last().unwrap() != k {
            w.push(k);
        }
    }
    *v = w;
}

/// Sort and dedup small u32 lists (insertion sort; falls back for long ones).
pub fn sort_dedup_u32(v: &mut Vec<u32>) {
    let n = v.len();
    if n > 32 {
        let mut ks: Vec<u64> = Vec::with_capacity(n);
        for x in v.iter() {
            ks.push(*x as u64);
        }
        sort_dedup(&mut ks);
        v.clear();
        for k in &ks {
            v.push(*k as u32);
        }
        return;
    }
    let mut i = 1;
    while i < n {
        let x = v[i];
        let mut j = i;
        while j > 0 && v[j - 1] > x {
            v[j] = v[j - 1];
            j -= 1;
        }
        v[j] = x;
        i += 1;
    }
    v.dedup();
}

fn big_mul_add(a: &mut Vec<u32>, m: u32, c: u32) {
    let mut carry = c as u64;
    let mut i = 0;
    while i < a.len() {
        let t = a[i] as u64 * m as u64 + carry;
        a[i] = t as u32;
        carry = t >> 32;
        i += 1;
    }
    if carry > 0 {
        a.push(carry as u32);
    }
}

fn big_bits(a: &Vec<u32>) -> i64 {
    let mut i = a.len();
    while i > 0 {
        i -= 1;
        if a[i] != 0 {
            return i as i64 * 32 + 32 - a[i].leading_zeros() as i64;
        }
    }
    0
}

fn big_shl(a: &Vec<u32>, s: i64) -> Vec<u32> {
    let w = (s / 32) as usize;
    let b = (s % 32) as u32;
    let mut out = vec![0u32; w];
    let mut carry = 0u32;
    for x in a {
        if b == 0 {
            out.push(*x);
        } else {
            out.push((*x << b) | carry);
            carry = *x >> (32 - b);
        }
    }
    out.push(carry);
    out
}

/// a >= b ? (subtracting b from a when so)
fn big_sub_if_ge(a: &mut Vec<u32>, b: &Vec<u32>) -> bool {
    let n = if a.len() > b.len() { a.len() } else { b.len() };
    let mut i = n;
    while i > 0 {
        i -= 1;
        let x = if i < a.len() { a[i] } else { 0 };
        let y = if i < b.len() { b[i] } else { 0 };
        if x != y {
            if x < y {
                return false;
            }
            break;
        }
    }
    let mut borrow = 0i64;
    let mut i = 0;
    while i < a.len() {
        let y = if i < b.len() { b[i] as i64 } else { 0 };
        let t = a[i] as i64 - y - borrow;
        borrow = if t < 0 { 1 } else { 0 };
        a[i] = (t + (borrow << 32)) as u32;
        i += 1;
    }
    true
}

/// q * 2^e2 (plus a nonzero tail when sticky), correctly rounded to f64.
fn round_f64(q: u128, sticky: bool, e2: i64) -> f64 {
    let l = 128 - q.leading_zeros() as i64;
    let ue = l - 1 + e2;
    if ue > 1023 {
        return f64::INFINITY;
    }
    let p = if ue >= -1022 { 53 } else { 53 - (-1022 - ue) };
    let drop = l - p;
    let mut m: u128;
    if drop <= 0 {
        m = q << (-drop);
    } else if drop > 127 {
        m = 0;
    } else {
        m = q >> drop;
        let rem = q & ((1u128 << drop) - 1);
        let half = 1u128 << (drop - 1);
        if rem > half || (rem == half && (sticky || m & 1 == 1)) {
            m += 1;
        }
    }
    let mut x = m as f64;
    let mut k = e2 + drop;
    while k > 1023 {
        x *= f64::from_bits(2046u64 << 52);
        k -= 1023;
    }
    while k < -1022 {
        x *= f64::from_bits(1u64 << 52);
        k += 1022;
    }
    x * f64::from_bits(((k + 1023) as u64) << 52)
}

/// Decimal string to f64, correctly rounded (same results as str::parse);
/// small enough to avoid linking std's float parser and its tables.
pub fn parse_f64(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let rest = s[i..].to_ascii_lowercase();
    if rest == "inf" || rest == "infinity" || rest == "nan" {
        let v = if rest == "nan" { f64::NAN } else { f64::INFINITY };
        return Some(if neg { -v } else { v });
    }
    // Significant digits (leading zeros dropped) and the decimal exponent.
    let mut digs: Vec<u8> = Vec::new();
    let mut e10: i64 = 0;
    let mut any = false;
    let mut dot = false;
    while i < b.len() {
        let c = b[i];
        if c == b'.' && !dot {
            dot = true;
        } else if c >= b'0' && c <= b'9' {
            any = true;
            if !(digs.is_empty() && c == b'0') {
                digs.push(c - b'0');
            }
            if dot {
                e10 -= 1;
            }
        } else {
            break;
        }
        i += 1;
    }
    if !any {
        return None;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        let mut eneg = false;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            eneg = b[i] == b'-';
            i += 1;
        }
        let mut ex: i64 = 0;
        let mut ed = false;
        while i < b.len() && b[i] >= b'0' && b[i] <= b'9' {
            if ex < 100000 {
                ex = ex * 10 + (b[i] - b'0') as i64;
            }
            ed = true;
            i += 1;
        }
        if !ed {
            return None;
        }
        e10 += if eneg { -ex } else { ex };
    }
    if i != b.len() {
        return None;
    }
    // Digits after the dot counted in e10 include dropped leading zeros, so
    // e10 is relative to the last digit read: value = digs * 10^e10.
    while !digs.is_empty() && *digs.last().unwrap() == 0 {
        digs.pop();
        e10 += 1;
    }
    let sign = if neg { -1.0 } else { 1.0 };
    let nd = digs.len() as i64;
    if nd == 0 || nd + e10 < -342 {
        return Some(sign * 0.0);
    }
    if nd + e10 > 310 {
        return Some(sign * f64::INFINITY);
    }
    // Exact fast path.
    if nd <= 15 && e10 >= -22 && e10 <= 22 {
        let mut w = 0.0;
        for d in &digs {
            w = w * 10.0 + *d as f64;
        }
        let mut p = 1.0;
        let mut k = 0;
        while k < e10.abs() {
            p *= 10.0;
            k += 1;
        }
        return Some(sign * if e10 < 0 { w / p } else { w * p });
    }
    // Exact big-integer path. Beyond 800 digits only a sticky digit matters.
    let mut sticky_tail = false;
    if digs.len() > 800 {
        let cut = digs.len() - 800;
        digs.truncate(800);
        e10 += cut as i64;
        sticky_tail = true;
    }
    let mut n: Vec<u32> = vec![0];
    for d in &digs {
        big_mul_add(&mut n, 10, *d as u32);
    }
    if sticky_tail {
        big_mul_add(&mut n, 10, 1);
        e10 -= 1;
    }
    let mut p10: Vec<u32> = vec![1];
    let mut k = 0;
    while k < e10.abs() {
        big_mul_add(&mut p10, 10, 0);
        k += 1;
    }
    let v = if e10 >= 0 {
        let mut x: Vec<u32> = vec![0];
        let mut j = 0;
        // x = n * p10
        while j < p10.len() {
            let mut t = n.clone();
            big_mul_add(&mut t, p10[j], 0);
            let ts = big_shl(&t, 32 * j as i64);
            let mut carry = 0u64;
            let mut i = 0;
            while i < ts.len() || carry > 0 {
                if i >= x.len() {
                    x.push(0);
                }
                let s2 = x[i] as u64 + if i < ts.len() { ts[i] as u64 } else { 0 } + carry;
                x[i] = s2 as u32;
                carry = s2 >> 32;
                i += 1;
            }
            j += 1;
        }
        let l = big_bits(&x);
        let sh = if l > 120 { l - 120 } else { 0 };
        // Top 120 bits plus sticky.
        let mut q: u128 = 0;
        let mut st = false;
        let mut bit = l - 1;
        while bit >= 0 {
            let on = (x[(bit / 32) as usize] >> (bit % 32)) & 1 == 1;
            if bit >= sh {
                q = (q << 1) | on as u128;
            } else if on {
                st = true;
            }
            bit -= 1;
        }
        round_f64(q, st, sh)
    } else {
        // Scale so the quotient has 66-67 bits.
        let s2 = big_bits(&p10) + 66 - big_bits(&n);
        let mut r = big_shl(&n, if s2 > 0 { s2 } else { 0 });
        let den = big_shl(&p10, if s2 < 0 { -s2 } else { 0 });
        let mut q: u128 = 0;
        let mut bit: i64 = 70;
        while bit >= 0 {
            let d = big_shl(&den, bit);
            if big_sub_if_ge(&mut r, &d) {
                q |= 1u128 << bit;
            }
            bit -= 1;
        }
        let st = big_bits(&r) > 0;
        round_f64(q, st, -s2)
    };
    Some(sign * v)
}
