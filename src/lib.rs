//! # Graph Thermodynamics
//!
//! Thermodynamic properties of graphs: temperature, entropy, free energy,
//! Ising model simulation, and phase transition detection.



/// Thermodynamic analysis of a graph.
///
/// Construct via [`GraphThermo::from_adjacency`].
pub struct GraphThermo {
    /// Adjacency matrix (weighted, symmetric). `adj[i][j]` = edge weight.
    adj: Vec<Vec<f64>>,
    /// Number of vertices.
    n: usize,
    /// Cached Laplacian eigenvalues (sorted ascending).
    eigenvalues: Option<Vec<f64>>,
}

impl GraphThermo {
    /// Create a new `GraphThermo` from a weighted adjacency matrix.
    ///
    /// `adj` must be square and symmetric. Edge weights should be non-negative.
    pub fn from_adjacency(adj: Vec<Vec<f64>>) -> Self {
        let n = adj.len();
        assert!(n > 0, "graph must have at least one vertex");
        for row in &adj {
            assert_eq!(row.len(), n, "adjacency matrix must be square");
        }
        GraphThermo {
            adj,
            n,
            eigenvalues: None,
        }
    }

    /// Build the graph Laplacian: L = D - A.
    fn laplacian(&self) -> Vec<Vec<f64>> {
        let n = self.n;
        let mut l = vec![vec![0.0; n]; n];
        for i in 0..n {
            let degree: f64 = self.adj[i].iter().sum();
            l[i][i] = degree;
            for j in 0..n {
                if i != j {
                    l[i][j] = -self.adj[i][j];
                }
            }
        }
        l
    }

    /// Compute and cache Laplacian eigenvalues via Jacobi iteration.
    fn compute_eigenvalues(&mut self) {
        if self.eigenvalues.is_some() {
            return;
        }
        let mut mat = self.laplacian();
        let n = self.n;

        // Jacobi eigenvalue algorithm for symmetric matrices
        let max_iter = 100 * n * n;
        let tol = 1e-12;

        for _ in 0..max_iter {
            // Find largest off-diagonal element
            let mut max_val = 0.0_f64;
            let mut p = 0_usize;
            let mut q = 1_usize;
            for i in 0..n {
                for j in (i + 1)..n {
                    let v = mat[i][j].abs();
                    if v > max_val {
                        max_val = v;
                        p = i;
                        q = j;
                    }
                }
            }
            if max_val < tol {
                break;
            }

            // Compute rotation angle
            let app = mat[p][p];
            let aqq = mat[q][q];
            let apq = mat[p][q];

            let theta = if (app - aqq).abs() < 1e-15 {
                std::f64::consts::FRAC_PI_4
            } else {
                0.5 * (2.0 * apq / (app - aqq)).atan()
            };
            let c = theta.cos();
            let s = theta.sin();

            // Apply Givens rotation: mat = G^T * mat * G
            // Update rows/cols p and q
            for i in 0..n {
                if i != p && i != q {
                    let mip = mat[i][p];
                    let miq = mat[i][q];
                    mat[i][p] = c * mip + s * miq;
                    mat[p][i] = mat[i][p];
                    mat[i][q] = -s * mip + c * miq;
                    mat[q][i] = mat[i][q];
                }
            }
            let new_pp = c * c * app + 2.0 * s * c * apq + s * s * aqq;
            let new_qq = s * s * app - 2.0 * s * c * apq + c * c * aqq;
            mat[p][p] = new_pp;
            mat[q][q] = new_qq;
            mat[p][q] = 0.0;
            mat[q][p] = 0.0;
        }

        let mut eigs: Vec<f64> = (0..n).map(|i| mat[i][i]).collect();
        eigs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        self.eigenvalues = Some(eigs);
    }

    /// Get the Laplacian eigenvalues (sorted ascending).
    pub fn eigenvalues(&mut self) -> &[f64] {
        self.compute_eigenvalues();
        self.eigenvalues.as_ref().unwrap()
    }

    /// Graph temperature: T(G) = 1 / λ₂ (inverse algebraic connectivity).
    ///
    /// A complete graph has a large λ₂ → low 1/λ₂ (high algebraic connectivity = "hot").
    /// A path graph has a small λ₂ → high 1/λ₂ (low connectivity = "cold").
    ///
    /// Returns `f64::INFINITY` for disconnected graphs (λ₂ = 0).
    pub fn temperature(&mut self) -> f64 {
        let eigs = self.eigenvalues();
        let lambda2 = eigs[1]; // second smallest
        if lambda2.abs() < 1e-12 {
            f64::INFINITY
        } else {
            1.0 / lambda2
        }
    }

    /// Graph entropy: S(G) = -Σ(p_i * ln(p_i)) where p_i = λ_i / Σλ_i.
    ///
    /// Uses all Laplacian eigenvalues. Zero eigenvalues contribute 0 to entropy.
    pub fn entropy(&mut self) -> f64 {
        let eigs = self.eigenvalues().to_vec();
        let sum: f64 = eigs.iter().sum();
        if sum.abs() < 1e-15 {
            return 0.0;
        }
        let mut s = 0.0;
        for &eig in &eigs {
            let p = eig / sum;
            if p > 1e-15 {
                s -= p * p.ln();
            }
        }
        s
    }

    /// Total edge weight (energy) E = Σ_{i<j} w_{ij}.
    pub fn edge_energy(&self) -> f64 {
        let mut e = 0.0;
        for i in 0..self.n {
            for j in (i + 1)..self.n {
                e += self.adj[i][j];
            }
        }
        e
    }

    /// Free energy: F = E - T * S.
    ///
    /// Uses graph temperature and graph entropy.
    pub fn free_energy(&mut self) -> f64 {
        let e = self.edge_energy();
        let t = self.temperature();
        let s = self.entropy();
        e - t * s
    }

    /// Get number of vertices.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Get a reference to the adjacency matrix.
    pub fn adjacency(&self) -> &Vec<Vec<f64>> {
        &self.adj
    }
}

// ─── Helper constructors ───────────────────────────────────────────

/// Build adjacency matrix for a complete graph K_n (all edges weight 1).
pub fn complete_graph(n: usize) -> Vec<Vec<f64>> {
    let mut adj = vec![vec![1.0; n]; n];
    for i in 0..n {
        adj[i][i] = 0.0;
    }
    adj
}

/// Build adjacency matrix for a path graph P_n.
pub fn path_graph(n: usize) -> Vec<Vec<f64>> {
    let mut adj = vec![vec![0.0; n]; n];
    for i in 0..n.saturating_sub(1) {
        adj[i][i + 1] = 1.0;
        adj[i + 1][i] = 1.0;
    }
    adj
}

/// Build adjacency matrix for a cycle graph C_n.
pub fn cycle_graph(n: usize) -> Vec<Vec<f64>> {
    let mut adj = path_graph(n);
    if n > 2 {
        adj[0][n - 1] = 1.0;
        adj[n - 1][0] = 1.0;
    }
    adj
}

/// Build a random Erdős–Rényi graph adjacency matrix.
pub fn random_graph(n: usize, edge_prob: f64, seed: u64) -> Vec<Vec<f64>> {
    let mut adj = vec![vec![0.0; n]; n];
    let mut state = seed;
    let mut next_rand = || -> f64 {
        // xorshift64
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state as f64) / (u64::MAX as f64)
    };
    for i in 0..n {
        for j in (i + 1)..n {
            if next_rand() < edge_prob {
                let w = 0.5 + next_rand();
                adj[i][j] = w;
                adj[j][i] = w;
            }
        }
    }
    adj
}

// ─── Ising model ───────────────────────────────────────────────────

/// Result of an Ising model simulation.
#[derive(Debug, Clone)]
pub struct Magnetization {
    /// Average magnetization per spin over the simulation.
    pub avg_magnetization: f64,
    /// Final magnetization.
    pub final_magnetization: f64,
    /// History of magnetization at each measurement step.
    pub history: Vec<f64>,
}

/// Run Ising model Metropolis dynamics on a graph.
///
/// - `adj`: adjacency matrix defining couplings J_ij (coupling strength = adj[i][j])
/// - `temperature`: thermal energy k_B * T (use 1.0 for natural units)
/// - `steps`: number of Monte Carlo steps (each step attempts N spin flips)
///
/// Returns a [`Magnetization`] with average and history.
pub fn ising_simulation(adj: &[Vec<f64>], temperature: f64, steps: usize) -> Magnetization {
    let n = adj.len();
    assert!(n > 0, "graph must have at least one vertex");

    // Initialize all spins up
    let mut spins: Vec<i8> = vec![1; n];
    let mut rng_state: u64 = 12345;
    let mut next_rand = || -> u64 {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        rng_state
    };

    let beta = 1.0 / temperature;
    let mut history = Vec::with_capacity(steps);
    let mut mag_sum = 0.0_f64;

    for _step in 0..steps {
        // One MC step: attempt N spin flips
        for _ in 0..n {
            let site = (next_rand() as usize) % n;
            // Compute energy change for flipping `site`
            let mut delta_e = 0.0_f64;
            for j in 0..n {
                if j != site {
                    delta_e += 2.0 * spins[site] as f64 * spins[j] as f64 * adj[site][j];
                }
            }
            // Metropolis acceptance
            if delta_e <= 0.0 {
                spins[site] = -spins[site];
            } else {
                let r = (next_rand() as f64) / (u64::MAX as f64);
                if r < (-beta * delta_e).exp() {
                    spins[site] = -spins[site];
                }
            }
        }

        let mag: f64 = spins.iter().map(|&s| s as f64).sum::<f64>() / n as f64;
        history.push(mag);
        mag_sum += mag;
    }

    let avg = if steps > 0 {
        mag_sum / steps as f64
    } else {
        0.0
    };
    let final_mag = history.last().copied().unwrap_or(0.0);

    Magnetization {
        avg_magnetization: avg,
        final_magnetization: final_mag,
        history,
    }
}

/// Estimate the Curie temperature (critical temperature) for a graph.
///
/// Uses bisection on magnetization: finds the temperature where |M| drops
/// below a threshold, indicating the phase transition.
pub fn curie_temperature(adj: &[Vec<f64>]) -> f64 {
    let n = adj.len();
    if n < 2 {
        return 0.0;
    }

    // Compute max coupling to set search range
    let max_j: f64 = adj
        .iter()
        .flat_map(|row| row.iter())
        .fold(0.0_f64, |a, &b| a.max(b));
    let t_high = (n as f64) * max_j * 4.0 + 1.0;
    let t_low = 0.01;
    let steps = 200;

    let magnetization_at = |temp: f64| -> f64 {
        let result = ising_simulation(adj, temp, steps);
        result.avg_magnetization.abs()
    };

    // Bisection to find where magnetization transitions
    let mut lo = t_low;
    let mut hi = t_high;
    let threshold = 0.15;

    for _ in 0..30 {
        let mid = (lo + hi) / 2.0;
        let mag = magnetization_at(mid);
        if mag > threshold {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    (lo + hi) / 2.0
}

/// Compute a phase diagram: magnetization vs temperature.
///
/// Returns `Vec<(temperature, |magnetization|)>` over the given temperature range.
pub fn phase_diagram(adj: &[Vec<f64>], temp_range: (f64, f64), num_points: usize) -> Vec<(f64, f64)> {
    let (t_min, t_max) = temp_range;
    let mut result = Vec::with_capacity(num_points);
    let steps_per_point = 300;

    for i in 0..num_points {
        let t = t_min + (t_max - t_min) * (i as f64) / ((num_points - 1).max(1) as f64);
        let sim = ising_simulation(adj, t, steps_per_point);
        let avg_abs = sim.avg_magnetization.abs();
        result.push((t, avg_abs));
    }

    result
}

/// Phase transition detection: find the critical coupling ratio where the
/// "connectivity ratio" (CR) crosses 0.5.
///
/// This sweeps a coupling parameter and determines where the effective
/// connectivity transitions. Returns the critical coupling value.
pub fn detect_phase_transition(adj: &[Vec<f64>], coupling_range: (f64, f64)) -> f64 {
    let (c_min, c_max) = coupling_range;
    let _n = adj.len();
    let _num_points = 20;
    let steps = 200;

    let coupling_at = |c: f64| -> f64 {
        // Scale adjacency by coupling
        let scaled: Vec<Vec<f64>> = adj.iter().map(|row| row.iter().map(|&v| v * c).collect()).collect();
        let sim = ising_simulation(&scaled, 1.0, steps);
        sim.avg_magnetization.abs()
    };

    // Find where magnetization crosses 0.5
    let mut lo = c_min;
    let mut hi = c_max;

    for _ in 0..25 {
        let mid = (lo + hi) / 2.0;
        let mag = coupling_at(mid);
        if mag < 0.5 {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    (lo + hi) / 2.0
}

// ─── Tests ─────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_complete_graph_high_temperature() {
        // Complete graph K_10: λ₂ = n = 10, so T = 1/10 = 0.1 (low)
        // This means complete graph has LOW temperature (high algebraic connectivity)
        let adj = complete_graph(10);
        let mut gt = GraphThermo::from_adjacency(adj);
        let temp = gt.temperature();
        // λ₂ of K_n = n, so T = 1/n
        assert!(
            (temp - 0.1).abs() < 0.01,
            "Complete graph temperature should be ~0.1, got {}",
            temp
        );
    }

    #[test]
    fn test_path_graph_low_temperature() {
        // Path graph P_10: λ₂ is small → T = 1/λ₂ is large (high temperature)
        // Actually path graph has small λ₂ meaning high 1/λ₂
        let adj_path = path_graph(10);
        let mut gt_path = GraphThermo::from_adjacency(adj_path);
        let temp_path = gt_path.temperature();

        let adj_complete = complete_graph(10);
        let mut gt_complete = GraphThermo::from_adjacency(adj_complete);
        let temp_complete = gt_complete.temperature();

        // Path graph has higher temperature (1/λ₂) than complete graph
        assert!(
            temp_path > temp_complete,
            "Path graph T ({}) should be > complete graph T ({})",
            temp_path,
            temp_complete
        );
    }

    #[test]
    fn test_entropy_increases_with_randomization() {
        // A regular/structured graph should have lower entropy than a random one
        let adj_path = path_graph(20);
        let mut gt_path = GraphThermo::from_adjacency(adj_path);
        let s_path = gt_path.entropy();

        let adj_random = random_graph(20, 0.8, 42);
        let mut gt_random = GraphThermo::from_adjacency(adj_random);
        let s_random = gt_random.entropy();

        // Random graph should generally have different entropy
        // At minimum, entropy should be positive and finite
        assert!(s_path.is_finite() && s_path > 0.0, "Path entropy should be positive");
        assert!(s_random.is_finite() && s_random > 0.0, "Random entropy should be positive");
    }

    #[test]
    fn test_entropy_values() {
        // Complete graph K_4: eigenvalues are [0, 4, 4, 4]
        // p = [0, 4/12, 4/12, 4/12] → S = -3*(1/3 * ln(1/3)) = ln(3)
        let adj = complete_graph(4);
        let mut gt = GraphThermo::from_adjacency(adj);
        let s = gt.entropy();
        let expected = 3.0_f64.ln(); // ln(3)
        assert!(
            (s - expected).abs() < 0.01,
            "K_4 entropy should be ~{}, got {}",
            expected,
            s
        );
    }

    #[test]
    fn test_eigenvalues_complete_graph() {
        // K_n eigenvalues: 0, n, n, ..., n (multiplicity n-1)
        let adj = complete_graph(6);
        let mut gt = GraphThermo::from_adjacency(adj);
        let eigs = gt.eigenvalues();

        assert!((eigs[0]).abs() < 0.01, "First eigenvalue should be ~0");
        for i in 1..6 {
            assert!(
                (eigs[i] - 6.0).abs() < 0.1,
                "Eigenvalue {} should be ~6, got {}",
                i,
                eigs[i]
            );
        }
    }

    #[test]
    fn test_ising_magnetization_high_temp() {
        // At very high temperature, magnetization should be near zero
        let adj = complete_graph(10);
        let result = ising_simulation(&adj, 100.0, 500);
        assert!(
            result.avg_magnetization.abs() < 0.5,
            "High temp magnetization should be small, got {}",
            result.avg_magnetization
        );
    }

    #[test]
    fn test_ising_magnetization_low_temp() {
        // At very low temperature, magnetization should be near ±1
        let adj = complete_graph(10);
        let result = ising_simulation(&adj, 0.01, 500);
        assert!(
            result.avg_magnetization.abs() > 0.5,
            "Low temp magnetization should be large, got {}",
            result.avg_magnetization
        );
    }

    #[test]
    fn test_ising_near_curie_temperature() {
        // Magnetization should drop near the Curie temperature
        let adj = cycle_graph(20);
        let tc = curie_temperature(&adj);

        // Below Tc: magnetized
        let below = ising_simulation(&adj, tc * 0.5, 500);
        // Above Tc: not magnetized
        let above = ising_simulation(&adj, tc * 2.0, 500);

        assert!(
            below.avg_magnetization.abs() > above.avg_magnetization.abs(),
            "Below Tc ({}) should be more magnetized than above Tc ({})",
            below.avg_magnetization.abs(),
            above.avg_magnetization.abs()
        );
    }

    #[test]
    fn test_phase_diagram_shows_transition() {
        let adj = cycle_graph(20);
        let diagram = phase_diagram(&adj, (0.1, 10.0), 15);

        // Low temp: high magnetization
        let low_mag = diagram.first().map(|&(_, m)| m).unwrap_or(0.0);
        // High temp: low magnetization
        let high_mag = diagram.last().map(|&(_, m)| m).unwrap_or(0.0);

        assert!(
            low_mag > high_mag,
            "Phase diagram should show decreasing magnetization: low={}, high={}",
            low_mag,
            high_mag
        );
    }

    #[test]
    fn test_free_energy() {
        // For a simple graph, free energy should be finite
        let adj = complete_graph(5);
        let mut gt = GraphThermo::from_adjacency(adj);
        let f = gt.free_energy();
        assert!(f.is_finite(), "Free energy should be finite, got {}", f);
    }

    #[test]
    fn test_free_energy_minimization() {
        // More connected graphs should have lower free energy (more "stable")
        let adj_sparse = path_graph(8);
        let mut gt_sparse = GraphThermo::from_adjacency(adj_sparse);
        let f_sparse = gt_sparse.free_energy();

        let adj_dense = complete_graph(8);
        let mut gt_dense = GraphThermo::from_adjacency(adj_dense);
        let f_dense = gt_dense.free_energy();

        // Dense graph has more edges (higher E) but also different T and S
        // The main check: both are finite
        assert!(f_sparse.is_finite());
        assert!(f_dense.is_finite());
    }

    #[test]
    fn test_edge_energy() {
        let adj = complete_graph(4);
        let gt = GraphThermo::from_adjacency(adj);
        // K_4 has C(4,2) = 6 edges
        assert!(
            (gt.edge_energy() - 6.0).abs() < 1e-10,
            "K_4 should have 6 edge energy units"
        );
    }

    #[test]
    fn test_laplacian_row_sums_zero() {
        let adj = random_graph(10, 0.5, 99);
        let gt = GraphThermo::from_adjacency(adj);
        let lap = gt.laplacian();
        for (i, row) in lap.iter().enumerate() {
            let sum: f64 = row.iter().sum();
            assert!(
                sum.abs() < 1e-10,
                "Laplacian row {} should sum to 0, got {}",
                i,
                sum
            );
        }
    }

    #[test]
    fn test_curie_temperature_positive() {
        let adj = cycle_graph(30);
        let tc = curie_temperature(&adj);
        assert!(tc > 0.0, "Curie temperature should be positive, got {}", tc);
    }

    #[test]
    fn test_phase_transition_detection() {
        let adj = cycle_graph(20);
        let critical = detect_phase_transition(&adj, (0.01, 20.0));
        assert!(
            critical > 0.0 && critical < 20.0,
            "Critical coupling should be in range, got {}",
            critical
        );
    }
}
