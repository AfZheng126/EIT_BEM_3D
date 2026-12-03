use structures::{A1, A2};


pub fn solve_linear_programming_problem(source_distribution: A1, target_distribution: A1, sources: &A2, targets: &A2) -> (f64, A1) {
    // println!("sources = {:?}", source_distribution);
    // println!("target = {:?}", target_distribution);
    let costs = quadratic_cost(sources, targets);
    // println!("cost = {:?}", costs);

    let mut transport_problem = TransportProblem::new(costs, source_distribution, target_distribution);

    // let t = transport_problem.check_balance();
    let (value, _allocations, u, _v) = transport_problem.modi();

    return (value, u);
}

// compute the quadratic costs between the points (L2^2 distance of the points, maybe should change to geodesic distance)
fn quadratic_cost(x: &A2, y: &A2) -> A2 {
    let n = x.nrows();
    let m = y.nrows();
    let d = x.ncols();

    let mut costs = A2::zeros((n, m));
    for i in 0..n {
        let current_x = x.row(i).to_owned();
        for j in 0..m {
            let current_y = y.row(j).to_owned();
            let difference = &current_x - current_y;
            
            let mut s = 0.0;
            for k in 0..d {
                let diff = difference[k];
                s += diff * diff;
            }
            costs[[i, j]] = s;
        }
    }
    // turn costs into a vector
    costs
}

#[derive(Debug, Clone)]
pub struct TransportProblem {
    pub costs: A2, // m x n cost matrix
    pub supply: A1,     // length m
    pub demand: A1,     // length n
}

impl TransportProblem {
    pub fn m(&self) -> usize { self.costs.nrows() }
    pub fn n(&self) -> usize { self.costs.ncols() }

    pub fn new(costs: A2, supply: A1, demand: A1) -> TransportProblem {
        TransportProblem { costs, supply, demand}
    }

    /// Northwest-corner rule: gives a basic feasible solution with
    /// exactly m + n - 1 basic cells (non-degenerate case).
    fn northwest_corner(&mut self) -> A2 {
        let (m, n) = (self.m(), self.n());
        let mut alloc = A2::zeros((m, n));
        let mut remaining_supply= self.supply.clone();
        let mut remaining_demand= self.demand.clone();
        let (mut i, mut j) = (0usize, 0usize);

        while i < m && j < n {
            let quantity = remaining_supply[i].min(remaining_demand[j]);
            alloc[[i,j]] = quantity;
            remaining_supply[i] -= quantity;
            remaining_demand[j] -= quantity;

            let supply_exhausted = remaining_supply[i].abs() < 1e-12;
            let demand_exhausted = remaining_demand[j].abs() < 1e-12;

            // If supply exhausted, move down; else move right.
            if supply_exhausted && demand_exhausted {
                // DEGENERACY: both row and column are satisfied at once.
                // We must advance one direction and place an epsilon
                // in the cell we "skip" so the basis stays at m+n-1.
                if i + 1 < m {
                    i += 1;
                    // Place epsilon at the new (i, j) so this column isn't lost.
                } else if j + 1 < n {
                    j += 1;
                    // Place epsilon at the new (i, j) so this row isn't lost.
                } else {
                    break; // Reached the last cell; no epsilon needed.
                }
            } else if supply_exhausted && i + 1 < m {
                i += 1;
            } else if demand_exhausted && j + 1 < n {
                j += 1;
            } else {
                break;
            }
        }

        alloc
    }

    /// The MODI / network-simplex main loop.
    fn modi(&mut self) -> (f64, A2, A1, A1) {
        let epsilon = 1e-12;
        let mut alloc = self.northwest_corner();

        // println!("alloc =");
        // display_matrix(&alloc);

        let (m, n) = (self.m(), self.n());
        let max_iter = 10_000;

        let rows = self.costs.nrows();
        let cols = self.costs.ncols();

        // Initialize u and v arrays
        let mut u = A1::zeros(m);
        let mut v = A1::zeros(n);   

        for _ in 0..max_iter {
            let basis = build_basis_padded(&alloc); 

            // Solve the system of equations u_i + v_j = c_ij
            let (matrix, b, chosen_column) = build_dual_square(&self.costs, &alloc, &basis, epsilon);
            // solve linear system
            let x = gaussian_elimination::guassian_elimination_real::gaussian_elimination_real(matrix, b);
            (u, v) = unpack_duals(&x, m, n, chosen_column);
            // println!("u = {:?}\nv = {:?}", u, v);

            // Compute Improvement Indices (Opportunity Cost) for Unoccupied Cells
            // d_ij = c_ij - u_i - v_j
            let mut max_negative_idx: Option<(usize, usize)> = None;
            let mut max_neg_val = 0.0; // We want the largest negative value (closest to 0 but negative)

            let cost = self.costs.clone();
            for i in 0..rows {
                for j in 0..cols {
                    if basis[[i, j]] == 0.0 { // Unoccupied cell
                        let d_ij = cost[[i, j]] - u[i] - v[j];
                        if d_ij < max_neg_val {
                            max_neg_val = d_ij;
                            max_negative_idx = Some((i, j));
                        }
                    }
                }
            }

            // 5. Check Optimality
            if max_negative_idx.is_none() {
                // println!("Optimal solution reached.");

                let total_cost = calculate_total_cost(&self.costs, &alloc);
                return (total_cost, alloc.clone(), u, v);
            }

            // 6. Find Closed Path and Reallocate
            let (enter_r, enter_c) = max_negative_idx.unwrap();
            // println!("Entering cell: ({}, {}) with cost reduction {}", enter_r, enter_c, max_neg_val);

            // We need to find a cycle in the graph of occupied cells + entering cell.
            // This is a standard problem: Find alternating cycle.
            if let Some(path) = find_cycle(&alloc, &basis, (enter_r, enter_c)) {
                // Determine theta (min allocation on negative positions)
                // The path starts with the entering cell (positive) then alternates.
                let mut theta = std::f64::INFINITY;

                // println!("final path = {:?}", path); 
                let mut path = path.clone();
                path.pop(); // remove the last element as it is a cycle

                // println!("alloc =");
                // display_matrix(&alloc);
                let mut past_thetas = Vec::new();

                // Positions in path: index 0 is entering (+), 1 is (-), 2 is (+), etc.
                for (idx, &(r, c)) in path.iter().enumerate() {
                    if idx % 2 != 0 { // Negative position
                        // println!("{:?}, ({:?}, {:?}) = {:?}", idx, r, c, alloc[[r, c]]);
                        past_thetas.push(alloc[[r, c]]);
                        if alloc[[r, c]] < theta {
                            theta = alloc[[r, c]];
                        }
                    }
                }

                if theta.is_infinite() || theta == 0.0 {
                    // This might happen if the cycle is degenerate or something is wrong.
                    // Usually theta is > 0.
                    println!("Warning: Theta is zero or infinite. Possible degeneracy issue.");
                    println!("final path = {:?}", path);

                    println!("alloc");
                    display_matrix(&alloc);

                    println!("source = {:?}", self.supply);
                    println!("target = {:?}", self.demand);

                    println!("u");
                    display_vector(&u);

                    println!("v");
                    display_vector(&v);
                    // panic!("something went wrong");

                    // Break to avoid infinite loop
                    let total_cost = calculate_total_cost(&self.costs, &alloc);

                    return (total_cost, alloc.clone(), u, v);
                }

                // println!("Theta (reallocation amount): {}", theta);

                // 8. Update Allocations
                for (idx, &(r, c)) in path.iter().enumerate() {
                    if idx % 2 == 0 {
                        // Plus position
                        alloc[[r, c]] += theta;
                    } else {
                        // Minus position
                        alloc[[r, c]] -= theta;
                    }
                }

                // println!("new allocation");
                // display_matrix(&alloc);
            } else {
                eprintln!("Error: Could not find a closed path for entering cell ({}, {}).", enter_r, enter_c);
                break;
            }
        }

        // Return final (should not be reached due to break/return, but needed for types)
        let total_cost = calculate_total_cost(&self.costs, &alloc);
        return (total_cost, alloc.clone(), u, v);
    }
}

// find which column has the most allocations
fn find_column_with_largest_allocation(alloc: &A2, epsilon: f64) -> usize {
    let (_m, n) = alloc.dim();
    let mut best_col = 0;
    let mut best_count = 0;

    for j in 0..n {
        let count = (0..alloc.nrows())
            .filter(|&i| alloc[[i, j]] > epsilon)
            .count();
        if count > best_count {
            best_count = count;
            best_col = j;
        }
    }

    best_col
}

/// Calculates the total cost of an allocation.
fn calculate_total_cost(cost: &A2, alloc: &A2) -> f64 {
    (cost * alloc).sum()
}

/// Find the cycle in the basis tree when adding nonbasic edge (ei, ej).
/// Returns the cycle as a list of cells starting and ending at (ei, ej),
/// with (ei, ej) first. Signs alternate +, -, +, -, ...
fn find_cycle(alloc: &A2, basis: &A2, start: (usize, usize)) -> Option<Vec<(usize, usize)>> {

    let mut visited = std::collections::HashSet::new();
    let mut path = Vec::new();
    
    // Start at the entering cell
    path.push(start);

     // Start DFS from start. We can start with either horizontal or vertical.
    // Let's try horizontal first (direction=0).
    if dfs(start, start, 0, alloc, basis, &mut path, &mut visited) {
        return Some(path);
    }
    
    // Try vertical first if horizontal didn't work
    visited.clear();
    path.clear();
    path.push(start);
    visited.insert(start);
    if dfs(start, start, 1, alloc, basis, &mut path, &mut visited) {
        return Some(path);
    }
    
    None
}

fn dfs(current: (usize, usize), start: (usize, usize), direction: usize, // 0 = Horizontal, 1 = Vertical
    alloc: &A2, basis: &A2, path: &mut Vec<(usize, usize)>,
    visited: &mut std::collections::HashSet<(usize, usize)>
) -> bool {
    let rows = alloc.nrows();
    let cols = alloc.ncols();
    
    // If we are back at start and path length > 1, we found a cycle.
    // But we only want to return to start at the end of a move.
    if path.len() > 1 && current == start {
        return true;
    }
    
    // Try moves
    if direction == 0 {
        // Horizontal move: same row, different col
        let (r, _) = current;
        for c in 0..cols {
            if c != current.1 {
                let next = (r, c);
                // Can move to this cell if it's occupied OR it's the start (to close loop)
                // And we haven't visited it yet (except start at end)
                if (basis[[r, c]] > 0.0 || next == start) && !visited.contains(&next) { 
                    visited.insert(next);
                    path.push(next);
                    if dfs(next, start, 1, alloc, basis, path, visited) {
                        return true;
                    }
                    path.pop();
                    visited.remove(&next);
                }
            }
        }
    } else {
        // Vertical move: same col, different row
        let (_, c) = current;
        for r in 0..rows {
            if r != current.0 {
                let next = (r, c);
                if (basis[[r, c]] > 0.0 || next == start) && !visited.contains(&next) {
                    visited.insert(next);
                    path.push(next);
                    if dfs(next, start, 0, alloc, basis, path, visited) {
                        return true;
                    }
                    path.pop();
                    visited.remove(&next);
                }
            }
        }
    }
    false
}

/// Builds a square (m + n - 1) x (m + n - 1) linear system for the duals
/// (u_i, v_j) by fixing v_{pivot_col} = 0.
///
/// Unknown layout (length m + n - 1):
///   x[0..m]        = u_0, u_1, ..., u_{m-1}
///   x[m..m+n-1]    = v_j for all j != pivot_col, in increasing j order
///
/// Each basic cell (i, j) with alloc[[i, j]] > epsilon yields one row:
///   u_i + v_j = c_ij
/// If j == pivot_col, the row becomes u_i = c_ij (since v_{pivot_col} = 0).
///
/// # Returns
/// `(A, b, pivot_col)` where A is `(m+n-1) x (m+n-1)` and b has length `m+n-1`.
/// The pivot column is also returned so you can reconstruct the full v vector.
pub fn build_dual_square(
    cost: &A2,
    alloc: &A2,
    basis: &A2,
    epsilon: f64,
) -> (A2, A1, usize) {
    let m = cost.nrows();
    let n = cost.ncols();
    // assert_eq!(alloc.shape(), cost.shape(), "alloc and cost must have the same shape");

    let pivot_col = find_column_with_largest_allocation(alloc, epsilon);
    // println!("pivot column = {:?}", pivot_col);

    // Collect basic cells
    let basic_cells: Vec<(usize, usize)> = (0..m)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .filter(|&(i, j)| basis[[i, j]] > 0.0)
        .collect();

    let size = m + n - 1;
    let mut a = A2::zeros((size, size));
    let mut b = A1::zeros(size);

    // Map a non-pivot column j to its index in the unknown vector.
    // Columns are stored in increasing order, skipping pivot_col.
    let col_index_in_unknowns = |j: usize| -> Option<usize> {
        if j == pivot_col {
            None
        } else {
            // Count non-pivot columns strictly less than j
            let idx = if j < pivot_col { j } else { j - 1 };
            Some(m + idx)
        }
    };

    for (row, &(i, j)) in basic_cells.iter().enumerate() {
        // u_i coefficient is always 1
        a[[row, i]] = 1.0;

        // v_j coefficient is 1 unless j == pivot_col (then v_j = 0)
        if let Some(k) = col_index_in_unknowns(j) {
            a[[row, k]] = 1.0;
        }

        b[row] = cost[[i, j]];
    }

    (a, b, pivot_col)
}

/// Reconstructs the full u and v vectors (lengths m and n) from the square
/// system solution, inserting v_{pivot_col} = 0.
pub fn unpack_duals(x: &A1, m: usize, n: usize, pivot_col: usize) -> (A1, A1) {
    assert_eq!(x.len(), m + n - 1, "solution length must be m + n - 1");

    let u = x.slice(ndarray::s![0..m]).to_owned();
    let mut v = A1::zeros(n);
    for j in 0..n {
        if j == pivot_col {
            v[j] = 0.0;
        } else {
            let idx = if j < pivot_col { j } else { j - 1 };
            v[j] = x[m + idx];
        }
    }
    (u, v)
}

fn build_basis(alloc: &A2) -> A2 {
    let (m, n) = alloc.dim();
    let mut basis = A2::zeros((m, n));
    for i in 0..m {
        for j in 0..n {
            if alloc[[i, j]] > 0.0 {
                basis[[i, j]] = 1.0;
            }
        }
    }
    basis
}

fn build_basis_padded(alloc: &A2) -> A2 {
    let (m, n) = alloc.dim();
    let target = m + n - 1;

    // Start with the occupied cells.
    let mut basis = build_basis(alloc);
    let mut count: usize = basis.iter().filter(|&&x| x > 0.5).count();

    // Union-find over m + n nodes: 0..m = sources, m..m+n = destinations.
    let total = m + n;
    let mut parent: Vec<usize> = (0..total).collect();

    fn find(parent: &mut Vec<usize>, x: usize) -> usize {
        if parent[x] != x {
            let r = find(parent, parent[x]);
            parent[x] = r;
        }
        parent[x]
    }

    // Seed union-find with existing basics.
    for i in 0..m {
        for j in 0..n {
            if basis[[i, j]] > 0.5 {
                let a = find(&mut parent, i);
                let b = find(&mut parent, m + j);
                if a != b {
                    parent[a] = b;
                }
            }
        }
    }

    // Add cells until we reach m + n - 1.
    'outer: while count < target {
        for i in 0..m {
            for j in 0..n {
                if basis[[i, j]] > 0.5 {
                    continue;
                }
                let a = find(&mut parent, i);
                let b = find(&mut parent, m + j);
                if a != b {
                    basis[[i, j]] = 1.0;
                    parent[a] = b;
                    count += 1;
                    continue 'outer;
                }
            }
        }
        // If we get here, no more merging edges exist.
        // This shouldn't happen for a balanced transportation problem.
        break;
    }

    basis
}

fn display_matrix(matrix: &A2) {
    let n = matrix.shape()[0];
    let m = matrix.shape()[1];

    println!("------------");
    for i in 0..n {
        for j in 0..m {
            let d = &matrix[[i, j]];
            print!("{:?}\t", d);
        }
        print!("\n");
    }
    println!("------------");
}

fn display_vector(vector: &A1) {
    let n = vector.len();
    
    println!("------------");
    for i in 0..n {
        let d = vector[i];
        println!("{:?}", d);
    }
    println!("------------");
}