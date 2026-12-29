//! exp and tanh in f32 from plain multiplications and additions: good to a few
//! units in the last place, the same bits on every machine (the C library's
//! differ), and compilers turn the loop over eight values into vectors.

/// Whether the search rounds the quick way (MCTS_ROUND=1): these functions in place
/// of the C library's, the policy head in i16, and the spread of a node's values
/// looked at again only at every eighth visit. Off: bit for bit as before.
#[inline]
pub fn quick() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MCTS_ROUND").is_ok_and(|v| v != "0"))
}

/// `x[i] = e^x[i]` for `x[i] <= 0`.
#[inline]
pub fn exp_neg(x: &mut [f32]) {
    let mut it = x.chunks_exact_mut(8);
    for c in &mut it {
        let v: [f32; 8] = std::array::from_fn(|i| exp1(c[i]));
        c.copy_from_slice(&v);
    }
    for x in it.into_remainder() {
        *x = exp1(*x);
    }
}

#[inline(always)]
fn exp1(x: f32) -> f32 {
    let x = if x > -87.0 { x } else { -87.0 };
    // x = k ln 2 + r with |r| <= ln 2 / 2
    // SAFETY: between -126 and 0.
    let k = unsafe { (x * std::f32::consts::LOG2_E - 0.5).to_int_unchecked::<i32>() };
    let kf = k as f32;
    let r = x - kf * 0.693_359_4 + kf * 2.121_944_4e-4;
    // the series to the seventh power
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0 + r * (1.0 / 5040.0)))))));
    p * f32::from_bits(((k + 127) as u32) << 23)
}

#[inline]
pub fn tanh(x: f32) -> f32 {
    let e = exp1(-2.0 * x.abs());
    ((1.0 - e) / (1.0 + e)).copysign(x)
}

#[cfg(test)]
mod tests {
    #[test]
    fn near_the_exact_values() {
        let (mut far, mut far_t) = (0f64, 0f64);
        for i in 0..400_000 {
            let x = -(i as f32) * 2.1e-4;
            let mut v = [x; 11];
            super::exp_neg(&mut v);
            assert!(v.iter().all(|y| y.to_bits() == v[10].to_bits()));
            let want = (x as f64).exp();
            far = far.max((v[0] as f64 / want - 1.0).abs());
            for t in [x * 0.1, -x * 0.1] {
                far_t = far_t.max((super::tanh(t) as f64 - (t as f64).tanh()).abs());
            }
        }
        assert!(far < 4e-7 && far_t < 2e-7, "{far} {far_t}");
        let mut v = [0.0f32, -1000.0, f32::NEG_INFINITY];
        super::exp_neg(&mut v);
        assert!(v[0] == 1.0 && v[1] < 1e-37 && v[2] < 1e-37);
        assert_eq!(super::tanh(0.0), 0.0);
    }
}
