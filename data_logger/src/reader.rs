use libm::{cos, sin};
use num_complex::Complex64;
use structures::{A1, C1, C2};
use structures::pattern::Pattern;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::fs::File;
use std::io::{BufRead, BufReader};

// #[allow(dead_code)]
// pub fn read_true_voltages(directory: String, number_of_electrodes: usize, current: Complex64) -> (C2, C2) {
//     let mut true_voltages = Vec::new();

//     let mut current_injection_patterns = Vec::new();

//     // iterate over all possible injection patterns
//     for i in 0..number_of_electrodes {
//         for j in (i+1)..number_of_electrodes {
//             // current injection at electrode i and output at electrode j

//             // create current pattern (the right hand side)
//             let mut b = C1::zeros(number_of_electrodes);
//             b[i] = current;
//             b[j] = -current;
//             current_injection_patterns.push(b);
//             let file_location = directory.clone() + &i.to_string() + "_" + &j.to_string() + ".txt";
            
//             // read the data
//             let voltages = read_complex_file(&file_location).unwrap();
//             let v = C1::from_vec(voltages);
//             true_voltages.push(v);
//         }
//     }
    
//     let number_of_injection_patterns = number_of_electrodes * (number_of_electrodes - 1) / 2;
//     let mut matrix_injection_patterns = C2::zeros((number_of_electrodes, number_of_injection_patterns));
//     let mut matrix_voltages = C2::zeros((number_of_electrodes, number_of_injection_patterns));

//     for i in 0..number_of_injection_patterns {
//         let injection_pattern = &current_injection_patterns[i];
//         matrix_injection_patterns.column_mut(i).assign(injection_pattern);

//         let v = &true_voltages[i];
//         matrix_voltages.column_mut(i).assign(v);
//     }
    
//     (matrix_injection_patterns, matrix_voltages)
// }

pub fn read_true_voltages(directory: String, number_of_electrodes: usize, current: Complex64) -> (C2, C2) {

    let mut current_injection_patterns = Vec::new();

    let mut true_voltages = read_complex_matrix(&directory).unwrap();

    // iterate over all possible injection patterns
    for i in 0..number_of_electrodes {
        for j in (i+1)..number_of_electrodes {
            // current injection at electrode i and output at electrode j

            // create current pattern (the right hand side)
            let mut b = C1::zeros(number_of_electrodes);
            b[i] = current;
            b[j] = -current;
            current_injection_patterns.push(b);
        }
    }
    
    let number_of_injection_patterns = number_of_electrodes * (number_of_electrodes - 1) / 2;
    let mut matrix_injection_patterns = C2::zeros((number_of_electrodes, number_of_injection_patterns));

    for i in 0..number_of_injection_patterns {
        let injection_pattern = &current_injection_patterns[i];
        matrix_injection_patterns.column_mut(i).assign(injection_pattern);
    }

    // normalize the true voltages so that each column sums to zero. 
    for mut col in true_voltages.columns_mut() {
        let mean = col.sum() / Complex64::new(number_of_electrodes as f64, 0.0);
        col -= mean;
    }
    
    (matrix_injection_patterns, true_voltages)
}

#[allow(dead_code)]
pub fn read_specific_true_voltages(directory: String, patterns: &Vec<(usize, usize)>, number_of_electrodes: usize, current: Complex64) -> (C2, C2) {
    let mut true_voltages = Vec::new();

    let mut current_injection_patterns = Vec::new();

    // iterate over all possible injection patterns
    for (i, j) in patterns {
        // create current pattern (the right hand side)
        let mut b = C1::zeros(number_of_electrodes);
        b[*i] = current;
        b[*j] = -current;
        current_injection_patterns.push(b);
        let file_location = directory.clone() + &i.to_string() + "_" + &j.to_string() + ".txt";
        
        // read the data
        let voltages = read_complex_file(&file_location).unwrap();
        let v = C1::from_vec(voltages);
        true_voltages.push(v);
    }
    // convert to matrices

    let number_of_injection_patterns = patterns.len();
    let mut matrix_injection_patterns = C2::zeros((number_of_electrodes, number_of_injection_patterns));
    let mut matrix_voltages = C2::zeros((number_of_electrodes, number_of_injection_patterns));

    for i in 0..number_of_injection_patterns {
        let injection_pattern = &current_injection_patterns[i];
        matrix_injection_patterns.column_mut(i).assign(injection_pattern);

        let v = &true_voltages[i];
        matrix_voltages.column_mut(i).assign(v);
    }
    

    (matrix_injection_patterns, matrix_voltages)
}

#[allow(dead_code)]
pub fn create_patterns(patterns: Vec<(usize, usize)>, translation_of_layers: Vec<f64>, electrode_parameters: A1, electrodes_per_layer: Vec<usize>) -> HashMap<usize, Pattern> {
    let mut list_of_patterns = HashMap::new();

    // create centers for each electrode (I assume that each electrode has the same parameters)
    let mut centers: HashMap<usize, A1> = HashMap::new();

    let mut current_electrode_id = 0;
    let number_of_layers = electrodes_per_layer.len();
    for layer in 0..number_of_layers {
        let number_of_electrodes_in_current_layer = electrodes_per_layer[layer];
        let angles = A1::linspace(0.0, 2.0 * PI, number_of_electrodes_in_current_layer + 1);
        let mut angles_vec = angles.to_vec();
        angles_vec.pop(); // pop the last element as it is cyclic

        
        // rotate the coordinates
        for i in 0..number_of_electrodes_in_current_layer {
            let angle = angles_vec[i];
            let center = A1::from_vec(vec![cos(angle), sin(angle), translation_of_layers[layer]]);

            centers.insert(current_electrode_id, center);
            current_electrode_id += 1;
        }
    }


    let number_of_patterns = patterns.len();

    for id in 0..number_of_patterns {
        let (electrode_1_id, electrode_2_id) = patterns[id];

        let injection_centers = vec![centers[&electrode_1_id].clone(), centers[&electrode_2_id].clone()];

        let pattern = Pattern::new(id, 1, electrode_parameters.clone(), injection_centers);

        list_of_patterns.insert(id, pattern);

    }
    list_of_patterns
}

fn read_complex_file(path: &str) -> Result<Vec<Complex64>, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let mut complexes = Vec::new();

    for line in reader.lines() {
        let line = line?;
        let line = line.trim();
        
        if line.is_empty() {
            continue;
        }

        // Parse "2.146389870480897+2.146389870480897i" format
        let complex = parse_complex(line)?;
        complexes.push(complex);
    }

    Ok(complexes)
}

fn parse_complex(s: &str) -> Result<Complex64, Box<dyn std::error::Error>> {
    // Remove any whitespace and the trailing 'i'
    let s = s.trim().trim_end_matches('i');
    
    // Find the position of '+' or '-' that separates real and imaginary parts
    // But be careful with scientific notation and negative numbers
    let mut split_pos = None;
    let chars: Vec<char> = s.chars().collect();
    let mut i = 1; // Start from 1 to avoid the first character if it's a sign
    
    while i < chars.len() {
        if chars[i] == '+' || chars[i] == '-' {
            // Make sure this isn't part of scientific notation (e.g., 1.23e-4)
            if i > 0 && chars[i-1] != 'e' && chars[i-1] != 'E' {
                split_pos = Some(i);
                break;
            }
        }
        i += 1;
    }

    match split_pos {
        Some(pos) => {
            let (real_str, imag_str) = s.split_at(pos);
            let real = real_str.parse::<f64>()?;
            let imag = imag_str.parse::<f64>()?; // imag_str includes the sign
            Ok(Complex64::new(real, imag))
        }
        None => {
            // Only real part (no imaginary part specified)
            let real = s.parse::<f64>()?;
            Ok(Complex64::new(real, 0.0))
        }
    }
}

/// Read a tab-separated file and return an Array2<Complex64>
#[allow(dead_code)]
pub fn read_complex_matrix(filename: &str) -> Result<C2, Box<dyn std::error::Error>> {
    let file = File::open(filename)?;
    let reader = BufReader::new(file);
    
    let mut rows: Vec<Vec<Complex64>> = Vec::new();
    let mut ncols: Option<usize> = None;
    
    for line in reader.lines() {
        let line = line?;
        let line = line.trim();
        
        // Skip empty lines
        if line.is_empty() {
            continue;
        }
        
        // Split by tabs, but handle multiple tabs or spaces
        let parts: Vec<&str> = line.split('\t')
            .filter(|s| !s.trim().is_empty())
            .collect();
        
        if parts.is_empty() {
            continue;
        }
        
        let row: Vec<Complex64> = parts.iter()
            .map(|s| parse_complex(s).unwrap())
            .collect();
        
        // Validate consistent column count
        if let Some(expected) = ncols {
            if row.len() != expected {
                return Err(format!("Inconsistent row length: expected {}, got {}", expected, row.len()).into());
            }
        } else {
            ncols = Some(row.len());
        }
        
        rows.push(row);
    }
    
    if rows.is_empty() {
        return Err("No data rows found".into());
    }
    
    let nrows = rows.len();
    let ncols = ncols.unwrap();
    
    // Flatten rows into a 1D vector
    let flat: Vec<Complex64> = rows.into_iter().flatten().collect();
    
    // Convert to Array2
    C2::from_shape_vec((nrows, ncols), flat)
        .map_err(|e| format!("Failed to create Array2: {}", e).into())
}


pub fn get_all_patterns(n: usize) -> Vec<(usize, usize)> {
    let mut patterns = Vec::new();

    for i in 0..(n-1) {
        for j in (i+1)..n {
            patterns.push((i, j));
        }
    }
    patterns
}