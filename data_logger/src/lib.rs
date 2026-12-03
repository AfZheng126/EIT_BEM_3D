use std::fs::File;

use problem_inputs::constants::NUMBER_OF_SPHERICAL_HARMONICS;
use problem_inputs::problem_inputs::ProblemInputs;

use csv::Writer;

pub mod reader;

pub struct DataLogger {
    writer: Writer<File>,
    to_optimize: (bool, bool, bool)
}

impl DataLogger {
    pub fn new(problem_inputs: &ProblemInputs, folder_name: String, to_optimize: (bool, bool, bool)) -> DataLogger {
        let writer = Writer::from_path(&(&(folder_name.clone() + "optimization_log.csv"))).expect("Failed to create CSV writer");
        let mut logger = Self { writer, to_optimize };

        // write header
        let number_of_interfaces = problem_inputs.get_number_of_interfaces();
        let number_of_electrodes = problem_inputs.get_number_of_electrodes();
        logger.write_header(number_of_interfaces, number_of_electrodes);

        logger
    }

    fn write_header(&mut self, number_of_interfaces: usize, number_of_electrodes: usize) {
        let mut header = Vec::new();
        header.push("Iteration".to_string());

        // for background impedance
        if self.to_optimize.1 {
            header.push("Conductivity".to_string()); 
        }

        for _ in 0..number_of_interfaces - 1 {  // no need to save data of the outer interface
            if self.to_optimize.2 {
                header.push("Cx".to_string());
                header.push("Cy".to_string());
                header.push("Cz".to_string());
                for j in 0..(NUMBER_OF_SPHERICAL_HARMONICS + 1) {
                    header.push("S".to_string() + &j.to_string());
                }
            }

            if self.to_optimize.1 {
                header.push("Conductivity".to_string());
            }
        }

        if self.to_optimize.0 {
           // record contact impedance
            for i in 0..number_of_electrodes {  
                header.push("z_".to_string() + &i.to_string());
            }
        }

        header.push("error".to_string());

        self.writer.write_record(&header).expect("Failed to write CSV header");
    }

    pub fn log_iteration(&mut self, iteration: usize, problem_inputs: &ProblemInputs, loss: f64) -> csv::Result<()>{
        let mut record = Vec::new();

        record.push(iteration.to_string());

        let contact_impedances = problem_inputs.get_contact_impedances();
        let number_of_electrodes = problem_inputs.get_number_of_electrodes();
        let number_of_interfaces = problem_inputs.get_number_of_interfaces();
        let centers = problem_inputs.get_centers();
        let conductivities = problem_inputs.get_electrical_conductivities();
        let spherical_harmonics = problem_inputs.get_spherical_harmonic_coefficients();

        // log background impedance
        if self.to_optimize.1 {
            let conductivity = conductivities[0];
            let sign = if conductivity.im >= 0.0 { "+" } else { "" };
            let formatted = format!("{:.10}{}{:.10}i", conductivity.re, sign, conductivity.im);
            record.push(formatted)
        }

        for i in 0..number_of_interfaces - 1 {  // no need to save data of the outer interface
            if self.to_optimize.2 {
                let center = centers[i + 1].clone();
                let spherical_harmonic = spherical_harmonics[i + 1].clone();
                record.push(format!("{:.10}", center[0]));
                record.push(format!("{:.10}", center[1]));
                record.push(format!("{:.10}", center[2]));
                for j in 0..(NUMBER_OF_SPHERICAL_HARMONICS + 1) {
                    record.push(format!("{:.5}", spherical_harmonic[j]));
                }
            }
            
            if self.to_optimize.1 {
                let conductivity = conductivities[i + 1];
                let sign = if conductivity.im >= 0.0 { "+" } else { "" };
                let formatted = format!("{:.10}{}{:.10}i", conductivity.re, sign, conductivity.im);
                record.push(formatted);    
            }
        }

        if self.to_optimize.0 {
            for i in 0..number_of_electrodes {
                let impedance = contact_impedances[i];
                let sign = if impedance.im >= 0.0 { "+" } else { "" };
                let formatted = format!("{:.10}{}{:.10}i", impedance.re, sign, impedance.im);
                record.push(formatted);
            }
        }

        record.push(format!("{:.10}", loss));
        self.writer.write_record(&record)
    }

    pub fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }

}

pub struct InitialLogger {
    writer: Writer<File>
}

impl InitialLogger {
    pub fn new(problem_inputs: &ProblemInputs, folder_name: String) -> InitialLogger {
        let writer = Writer::from_path(&(&(folder_name.clone() + "initial_optimization_log.csv"))).expect("Failed to create CSV writer");
        let mut logger = Self { writer };

        // write header
        let number_of_electrodes = problem_inputs.get_number_of_electrodes();
        logger.write_header(number_of_electrodes);

        logger
    }

    fn write_header(&mut self, number_of_electrodes: usize) {
        let mut header = Vec::new();
        header.push("Iteration".to_string());

        header.push("Conductivity".to_string());

        for i in 0..number_of_electrodes {  // also record the background conductivity
            header.push("z_".to_string() + &i.to_string());
        }

        header.push("error".to_string());

        self.writer.write_record(&header).expect("Failed to write CSV header");
    }

    pub fn log_iteration(&mut self, iteration: usize, problem_inputs: &ProblemInputs, loss: f64) -> csv::Result<()>{
        let mut record = Vec::new();

        record.push(iteration.to_string());

        let contact_impedances = problem_inputs.get_contact_impedances();
        let number_of_electrodes = problem_inputs.get_number_of_electrodes();
        let conductivities = problem_inputs.get_electrical_conductivities();

        let conductivity = conductivities[0];
        let sign = if conductivity.im >= 0.0 { "+" } else { "" };
        let formatted = format!("{:.10}{}{:.10}i", conductivity.re, sign, conductivity.im);
        record.push(formatted);

        for i in 0..number_of_electrodes {  // no need to save data of the outer interface
            let impedance = contact_impedances[i];
            let sign = if impedance.im >= 0.0 { "+" } else { "" };
            let formatted = format!("{:.10}{}{:.10}i", impedance.re, sign, impedance.im);
            record.push(formatted);
        }

        record.push(format!("{:.10}", loss));
        self.writer.write_record(&record)
    }

    pub fn flush(&mut self) -> std::io::Result<()> {
        self.writer.flush()
    }

}