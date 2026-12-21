//! Stable Rust subset of the lane operations used by the CPU renderer.
//! Keep lane order, comparisons (including NaNs) and mask bits identical to std::simd.
#![allow(non_camel_case_types)]
use std::array::from_fn;
use std::ops::{Add, BitAnd, Div, Mul, Neg, Not, Sub};

pub(super) type f64x2 = Lanes<2>;
pub(super) type f64x4 = Lanes<4>;
pub(super) type mask64x4 = Mask<4>;

#[derive(Clone, Copy)]
pub(super) struct Lanes<const N: usize>([f64; N]);

#[derive(Clone, Copy)]
pub(super) struct Mask<const N: usize>([bool; N]);

impl<const N: usize> Lanes<N> {
    pub(super) fn splat(x: f64) -> Self { Self([x; N]) }
    pub(super) fn from_array(xs: [f64; N]) -> Self { Self(xs) }
    pub(super) fn to_array(self) -> [f64; N] { self.0 }
    pub(super) fn abs(self) -> Self { Self(self.0.map(f64::abs)) }
    pub(super) fn exp(self) -> Self { Self(self.0.map(f64::exp)) }
    pub(super) fn simd_lt(self, b: Self) -> Mask<N> { Mask(from_fn(|i| self.0[i] < b.0[i])) }
    pub(super) fn simd_le(self, b: Self) -> Mask<N> { Mask(from_fn(|i| self.0[i] <= b.0[i])) }
    pub(super) fn simd_gt(self, b: Self) -> Mask<N> { b.simd_lt(self) }
    pub(super) fn simd_ge(self, b: Self) -> Mask<N> { b.simd_le(self) }
}

impl<const N: usize> Mask<N> {
    pub(super) fn from_bitmask(bits: u64) -> Self { Self(from_fn(|i| bits & (1 << i) != 0)) }
    pub(super) fn to_bitmask(self) -> u64 {
        self.0.iter().enumerate().fold(0, |bits, (i, &v)| bits | ((v as u64) << i))
    }
    pub(super) fn select(self, yes: Lanes<N>, no: Lanes<N>) -> Lanes<N> {
        Lanes(from_fn(|i| if self.0[i] { yes.0[i] } else { no.0[i] }))
    }
}

macro_rules! binary {
    ($ty:ident, $trait:ident, $method:ident, $op:tt) => {
        impl<const N: usize> $trait for $ty<N> {
            type Output = Self;
            fn $method(self, b: Self) -> Self { Self(from_fn(|i| self.0[i] $op b.0[i])) }
        }
    };
}
binary!(Lanes, Add, add, +);
binary!(Lanes, Sub, sub, -);
binary!(Lanes, Mul, mul, *);
binary!(Lanes, Div, div, /);
binary!(Mask, BitAnd, bitand, &);

impl<const N: usize> Neg for Lanes<N> {
    type Output = Self;
    fn neg(self) -> Self { Self(self.0.map(|v| -v)) }
}

impl<const N: usize> Not for Mask<N> {
    type Output = Self;
    fn not(self) -> Self { Self(self.0.map(|v| !v)) }
}
