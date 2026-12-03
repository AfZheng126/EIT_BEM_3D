use num_complex::Complex64;

use crate::A1;

#[derive(Clone, Debug)]
pub struct ProblemInputs {
    number_of_interfaces: usize,
    electrical_conductivities: Vec<Complex64>,
    interface_type: Vec<usize>,
    interface_params: Vec<A1>,
    centers: Vec<A1>,
    spherical_harmonic_coefficients: Vec<A1>, 
    mesh_sizes: Vec<f64>,       // mesh size for my badly implemented distmesh with electrode boundary
    electrodes_per_layer: Vec<usize>,    // number of electrode plates on each layer
    translations_of_layers: Vec<f64>,
    number_of_electrode_nodes: usize,   // number of nodes to place on each electrode boundary (1/2 of the number of each electrode boundary for the torus boundary)
    contact_impedances: Vec<Complex64>,
}

impl ProblemInputs {
    pub fn new(number_of_interfaces: usize, electrical_conductivities: Vec<Complex64>, interface_type: Vec<usize>, interface_params: Vec<A1>, centers: Vec<A1>, spherical_harmonic_coefficients: Vec<A1>,
        mesh_sizes: Vec<f64>, translations_of_layers: Vec<f64>, electrodes_per_layer: Vec<usize>, mut number_of_electrode_nodes: usize, contact_impedances: Vec<Complex64>) -> ProblemInputs {
        
        let number_of_layers = electrodes_per_layer.len();
        if number_of_layers == 0 {
            number_of_electrode_nodes = 0;
        }

        ProblemInputs { number_of_interfaces, electrical_conductivities, interface_type, interface_params, centers, spherical_harmonic_coefficients,
            mesh_sizes, electrodes_per_layer, translations_of_layers, number_of_electrode_nodes, contact_impedances}
    }
    
    pub fn change_number_of_interfaces(&mut self, number_of_interfaces: usize) {
        self.number_of_interfaces = number_of_interfaces;
    }

    pub fn get_interface_types(&self) -> Vec<usize> {
        self.interface_type.clone()
    }

    pub fn get_interface_params(&self) -> Vec<A1> {
        self.interface_params.clone()
    }

    pub fn get_number_of_interfaces(&self) -> usize {
        self.number_of_interfaces
    }

    pub fn get_electrical_conductivities(&self) -> Vec<Complex64> {
        self.electrical_conductivities.clone()
    }

    pub fn get_centers(&self) -> Vec<A1> {
        self.centers.clone()
    }

    pub fn get_mesh_sizes(&self) -> Vec<f64> {
        self.mesh_sizes.clone()
    }

    pub fn get_number_of_electrode_nodes(&self) -> usize {
        self.number_of_electrode_nodes
    }

    pub fn get_electrodes_per_layer(&self) -> Vec<usize> {
        self.electrodes_per_layer.clone()
    }

    pub fn get_number_of_layers(&self) -> usize {
        self.electrodes_per_layer.len()
    }

    pub fn get_translations_of_layers(&self) -> Vec<f64> {
        self.translations_of_layers.clone()
    }

    pub fn get_number_of_electrodes(&self) -> usize {
        let mut total_number_of_interfaces = 0;
        for v in self.electrodes_per_layer.clone() {
            total_number_of_interfaces += v;
        }
        total_number_of_interfaces
    }

    pub fn get_contact_impedances(&self) -> Vec<Complex64> {
        self.contact_impedances.clone()
    }

    pub fn change_mesh_size(&mut self, new_mesh_size: Vec<f64>) {
        self.mesh_sizes = new_mesh_size;
    }

    pub fn update_centers(&mut self, new_centers: Vec<A1>) {
        self.centers = new_centers;
    }

    pub fn get_spherical_harmonic_coefficients(&self) -> Vec<A1> {
        self.spherical_harmonic_coefficients.clone()
    }

    pub fn update_spherical_harmonics(&mut self, new_spherical_harmonics: Vec<A1>) {
        self.spherical_harmonic_coefficients = new_spherical_harmonics;
    }

    pub fn update_electrical_conductivities(&mut self, new_electrical_conductivities: Vec<Complex64>) {
        self.electrical_conductivities = new_electrical_conductivities;
    }

    pub fn update_contact_impedances(&mut self, new_contact_impedances: Vec<Complex64>) {
        self.contact_impedances = new_contact_impedances;
    }

    pub fn display_parameters(&self, print_conductivity: bool, print_impedance: bool, print_shape: bool) {
        let centers = self.get_centers();
        let spherical_harmonic_coefficients = self.get_spherical_harmonic_coefficients();
        let elecetrical_conductivites = self.get_electrical_conductivities();
        let contact_impedances = self.get_contact_impedances();
        
        println!("number of interfaces = {:?}", self.number_of_interfaces);
        if print_conductivity {
            print_conductivities(&elecetrical_conductivites);
        }
        if print_impedance {
            print_contact_impedances(&contact_impedances);
        }
        if print_shape {
            println!("\tcenters:");
            print_vec_array_compact(&centers);
            println!("\tspherical harmonics:");
            print_vec_array_compact(&spherical_harmonic_coefficients);
        }
        println!("");
    }

}

fn print_contact_impedances(impedances: &Vec<Complex64>) {
    println!("\tImpedances: ");
    let mut switch = false;
    for i in 0..impedances.len() {
        let val = impedances[i];
        if switch {
            if val.im < 0.0 {
                print!("z_{:?}: {:.4} - {:.4}i\n", i, val.re, -val.im);
            } else {
                print!("z_{:?}: {:.4} + {:.4}i\n", i, val.re, val.im);
            }
            switch = false;
        } else {
            if val.im < 0.0 {
                print!("\t\tz_{:?}: {:.4} - {:.4}i, \t", i, val.re, -val.im);
            } else {
                print!("\t\tz_{:?}: {:.4} + {:.4}i, \t", i, val.re, val.im);
            }
            switch = true;
        }
    }
    if switch {
        print!("\n")
    }
}

fn print_conductivities(vec: &Vec<Complex64>) {
    println!("\telectrical conductivities:");
    for i in 0..vec.len() {
        let c = vec[i];
        println!("Interface {:?}: {:.10} + {:.10}", i, c.re, c.im);
    }

}

fn print_vec_array_compact(vec: &Vec<A1>) {
    vec.iter().enumerate().for_each(|(i, arr)| {
        let nums: Vec<String> = arr.iter().map(|x| format!("{:.4}", x)).collect();
        println!("{}: [{}]", i, nums.join(", "));
    });
}