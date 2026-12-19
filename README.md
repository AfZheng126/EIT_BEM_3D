# EIT_BEM_3D

## Setup

To run this code, first make sure Rust and Cargo is installed. Once those are properly installed, run 

```
cargo build --release
```

This will generate an executable file called *target/release/eit*. You can also just run the code directly via 

```
cargo run --release
```

## Changing which test to run

When attempting to simulate and run tests, open the file *eit/src/impedance_tests.rs*. 
Each function corresponds to either a simulation or a inverse solve. 
In each function, you will see where the input file and output file is named. These file names can be changed to suit your personal directories. 
Once all the file names are set, you can open the file *eit/src/main.rs* to select which function you are running. 

After all changes are made, you can update the executable using cargo build, or just run everything with cargo run. 
