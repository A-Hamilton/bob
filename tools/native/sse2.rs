//! What the first 64-bit processors have no instruction for, bit for bit as the instruction gives it: a * b + c with
//! one rounding, on which elementary.rs relies, and whole numbers. The C libraries' own are slower calls, and that of
//! Windows for the first is not always right. On a processor that has them:
//!     rustc -O --edition=2021 --test tools/native/sse2.rs -o /tmp/sse2 && /tmp/sse2

pub trait Fused {
    fn fused(self, b: Self, c: Self) -> Self;
}

impl Fused for f64 {
    #[inline(always)]
    fn fused(self, b: f64, c: f64) -> f64 {
        fused(self, b, c)
    }
}

#[inline(always)]
pub fn trunc(x: f64) -> f64 {
    if x.abs() < 4503599627370496.0 {
        // SAFETY: 2^52 fits.
        (unsafe { x.to_int_unchecked::<i64>() } as f64).copysign(x)
    } else {
        x
    }
}

#[inline(always)]
pub fn floor(x: f64) -> f64 {
    let t = trunc(x);
    if t > x { t - 1.0 } else { t }
}

#[inline(always)]
pub fn ceil(x: f64) -> f64 {
    let t = trunc(x);
    if t < x { t + 1.0 } else { t }
}

/// Halves go away from zero.
#[inline(always)]
pub fn round(x: f64) -> f64 {
    let t = trunc(x);
    if (x - t).abs() >= 0.5 { t + 1f64.copysign(x) } else { t }
}

/// Halves go to the even number.
#[inline(always)]
pub fn round_even(x: f64) -> f64 {
    let t = x.abs();
    if t < 4503599627370496.0 { ((t + 4503599627370496.0) - 4503599627370496.0).copysign(x) } else { x }
}

/// The two sum exactly to a + b.
#[inline(always)]
fn sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

/// The upper half of the bits, and the rest.
#[inline(always)]
fn halves(x: f64) -> (f64, f64) {
    let t = x * 134217729.0;
    let high = t - (t - x);
    (high, x - high)
}

/// Between 2^-400 and 2^400, so that nothing here overflows or loses bits at the lower end.
#[inline(always)]
fn near(x: f64) -> bool {
    (x.to_bits() >> 52 & 0x7ff).wrapping_sub(623) <= 800
}

/// a * b - p, where p is a * b rounded (Dekker).
#[inline(always)]
fn rest(a: f64, b: f64, p: f64) -> f64 {
    let ((ah, al), (bh, bl)) = (halves(a), halves(b));
    ((ah * bh - p) + ah * bl + al * bh) + al * bl
}

/// The same for all numbers.
#[inline(never)]
pub fn lost(a: f64, b: f64, p: f64) -> f64 {
    if near(a) & near(b) { rest(a, b, p) } else { any(a, b, -p) }
}

#[inline(never)]
fn fused(a: f64, b: f64, c: f64) -> f64 {
    if !(near(a) & near(b) & near(c)) {
        return any(a, b, c);
    }
    // The sum of c, the product and what that lost (Boldo and Melquiond, 2008): the last but one is rounded to odd,
    // one step towards what it lost if its last bit is 0. So only the last rounding shows.
    let p = a * b;
    let (uh, ul) = sum(c, rest(a, b, p));
    let (th, tl) = sum(p, uh);
    let (v, lost) = sum(tl, ul);
    let bits = v.to_bits();
    let step = (lost != 0.0) as u64 & !bits & 1;
    let back = (bits ^ lost.to_bits()) >> 63;
    th + f64::from_bits(bits + step - 2 * (step & back))
}

/// a * b + c for all numbers, in integers.
#[cold]
#[inline(never)]
fn any(a: f64, b: f64, c: f64) -> f64 {
    if a == 0.0 || b == 0.0 || !a.is_finite() || !b.is_finite() {
        return a * b + c;
    }
    if !c.is_finite() {
        return c + c;
    }
    if c == 0.0 {
        return a * b;
    }
    // The bits of a number, and the power of two of the last one.
    let parts = |x: f64| {
        let (e, m) = ((x.to_bits() >> 52 & 0x7ff) as i32, (x.to_bits() << 12 >> 12) as u128);
        if e == 0 { (m, -1074) } else { (m | 1 << 52, e - 1075) }
    };
    // With the highest bit at place 124.
    let up = |(m, e): (u128, i32)| {
        let k = m.leading_zeros() as i32 - 3;
        (m << k, e - k)
    };
    let ((ma, ea), (mb, eb)) = (parts(a), parts(b));
    let (mut x, mut y) = (up((ma * mb, ea + eb)), up(parts(c)));
    let (mut minus, mut other) = ((a < 0.0) != (b < 0.0), c < 0.0);
    if (y.1, y.0) > (x.1, x.0) {
        (x, y) = (y, x);
        (minus, other) = (other, minus);
    }
    // What does not fit leaves a 1 as the last bit.
    let odd = |m: u128, k: i32| if k > 126 { (m != 0) as u128 } else { m >> k | (m & ((1 << k) - 1) != 0) as u128 };
    let small = odd(y.0, x.1 - y.1);
    let m = if minus == other { x.0 + small } else { x.0 - small };
    if m == 0 {
        return 0.0;
    }
    // 53 bits, or fewer at the lower end, and two more to round by.
    let k = (73 - m.leading_zeros() as i32).max(-1076 - x.1);
    let m = if k > 0 { odd(m, k) } else { m << -k } as u64;
    let m = (m >> 2) + (m & 3 == 3 || m & 7 == 6) as u64;
    // Of a number with 53 bits, the highest is part of the exponent.
    let bits = (((x.1 + k + 1076) as u64) << 52) + m;
    f64::from_bits(bits.min(0x7ff << 52) | (minus as u64) << 63)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENDS: [f64; 16] = [0.0, 1.0, 0.5, 1.5, 2.5, 0.49999999999999994, 1.0 + f64::EPSILON, 1.0 - f64::EPSILON / 2.0, 5e-324,
                             f64::MIN_POSITIVE, f64::MAX, 4503599627370495.5, 4503599627370496.0, 1e19, f64::INFINITY, f64::NAN];

    #[target_feature(enable = "fma,sse4.1")]
    unsafe fn same(a: f64, b: f64, c: f64) {
        let p = a * b;
        for (what, got, want) in [("fused", fused(a, b, c), a.mul_add(b, c)), ("any", any(a, b, c), a.mul_add(b, c)), ("lost", lost(a, b, p), a.mul_add(b, -p)),
                                  ("floor", floor(a), a.floor()), ("ceil", ceil(a), a.ceil()), ("round", round(a), a.round()),
                                  ("trunc", trunc(a), a.trunc()), ("even", round_even(a), a.round_ties_even())] {
            assert!(got.to_bits() == want.to_bits() || got.is_nan() && want.is_nan(), "{what}({a:e}, {b:e}, {c:e}) = {got:e}, not {want:e}");
        }
    }

    #[test]
    fn the_same_bits_as_the_instructions() {
        assert!(is_x86_feature_detected!("fma"), "this processor has no fused multiply-add to compare with");
        let ends = || ENDS.into_iter().flat_map(|x| [x, -x]);
        for (a, (b, c)) in ends().flat_map(|a| ends().flat_map(move |b| ends().map(move |c| (a, (b, c))))) {
            unsafe { same(a, b, c) };
        }
        let mut s = 88172645463325252u64;
        let mut bits = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s.wrapping_mul(0x2545f4914f6cdd1d)
        };
        for i in 0..20_000_000 {
            // Numbers of every size, of like size, and with few bits, so that halves come up.
            let mut some = |wide: u64| {
                let (x, cut) = (bits(), bits());
                let x = if cut & 3 == 0 { x & !0 << (cut >> 2 & 31) + 20 } else { x };
                f64::from_bits(if wide == 0 { x } else { x & !(0x7ff << 52) | (1023 - wide + (cut >> 32) % (2 * wide)) << 52 })
            };
            let wide = [0, 3, 40, 500][i % 4];
            let (a, b, c) = (some(wide), some(wide), some(60));
            let c = [a * b * c, -a * b, -a * b * (1.0 + 2.0 * f64::EPSILON), some(0)][i / 4 % 4];
            unsafe { same(a, b, c) };
        }
    }
}
