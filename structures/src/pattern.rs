use ndarray_stats::DeviationExt;

use crate::A1;


pub struct Pattern {
    id: usize, // the pattern ID
    electrode_type: usize,  // the type of the electrodes. Assume that the electrodes are all identical
    size: A1,   // the size of the electrodes
    injection_centers: Vec<A1>    // centers of the electrodes that have a non-zero current injection. 
}

impl Pattern {
    pub fn new(id: usize, electrode_type: usize, size: A1, injection_centers: Vec<A1>) -> Pattern {
        Pattern { id, electrode_type, size, injection_centers }
    }

    pub fn set_id(&mut self, new_id: usize) {
        self.id = new_id;
    }

    pub fn get_id(&self) -> usize {
        self.id
    }

    fn get_injections(&self) -> Vec<A1> {
        self.injection_centers.clone()
    }

    fn get_electrode_type(&self) -> usize {
        self.electrode_type
    }

    fn get_electrode_size(&self) -> A1 {
        self.size.clone()
    }

    // centers and radii are of the inner interfaces
    pub fn should_injection_pattern_be_considered(&self, centers: &Vec<A1>, max_radii: &Vec<f64>) -> bool {    
        // get all the injection
        let injections = self.get_injections();

        let number_of_active_electrodes = injections.len();

        for i in 0..number_of_active_electrodes {
            let electrode_1_center = injections[i].clone();
            for j in 0..number_of_active_electrodes {
                if i == j {
                    continue;
                }
                let electrode_2_center = injections[j].clone();

                // check if the interfaces are kind of in the path of the two active electrodes
                if check_if_interfaces_are_between_electrodes(&electrode_1_center, &electrode_2_center, &self.get_electrode_size(), self.get_electrode_type(), centers, max_radii) {
                    return true;
                }


            }
        }

        return false;
    }

    pub fn print_active_centers(&self) {
        for center in &self.injection_centers {
            println!("center: {:?}", center);
        }
    } 
}



fn check_if_interfaces_are_between_electrodes(electrode_1_center: &A1, electrode_2_center: &A1, electrode_size: &A1, electrode_type: usize, centers: &Vec<A1>, max_radii: &Vec<f64>) -> bool {

    if electrode_type == 1 { // circular electrodes
        // approximate the electodes as sphers, so that their convex combination gives roughly a cylinder with spherically capped ends
        // since the electrode radius is the same, the cylinder part is perfectly cylindrical 

        // the radius of the cylinder is just the radius of the electrodes
        let radius = electrode_size[0];
        
        
        let direction = electrode_2_center - electrode_1_center;

        // normalize the direction
        let direction_norm = direction.l2_dist(&A1::zeros(3)).unwrap();

        let number_of_interfaces = centers.len();
        // check each interface 
        for i in 0..number_of_interfaces {
            let center = centers[i].clone();
            let max_radius = max_radii[i];

            // project vector of interface - electrode_1 onto direction
            let line = center.clone() - electrode_1_center;
            let projection = line.dot(&direction) / direction_norm.powi(2);

            // check if projection is within 0 and norm(direction)
            if 0.0 <= projection && projection <= direction_norm {
                // now check distance between interface center and projection point

                let projection_point = electrode_1_center + projection * direction.clone();

                let radial_distance = center.l2_dist(&projection_point).unwrap();

                if radial_distance < max_radius + radius {
                    // if at least one interface is in the path, return true
                    return true;
                }
            }
        }
    

    }


    return false;
}