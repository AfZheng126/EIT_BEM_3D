
use std::f64::consts::PI;

use dual_numbers::dual::Dual;

pub(crate) fn integrate_i0(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
    let mut angle_difference = phi_e.clone() - phi_s.clone();
    let branch_check = check_for_branch_cut(phi_e.clone(), phi_s.clone(), (radius_s.clone() + radius_e.clone()) / 2. , d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
    // println!("branch check: {:?}", &branch_check);
    if branch_check.get_value().re < 0.0 {
        angle_difference = angle_difference + 2. * PI;
    } else if branch_check.get_value().re > 2. * PI {
        angle_difference = angle_difference - 2. * PI;
    }
    //println!("angle difference: {:?}", &angle_difference);
    //println!("--- test: {:?}, {:?}", integral_1(c.clone(), radius_s.clone(), radius_e.clone()), integral_2(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone()));
    let value = angle_difference * integral_1(c.clone(), radius_s.clone(), radius_e.clone()) 
    + sign_e * integral_2(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone()) 
    - sign_s * integral_2(c.clone(), d_norm_s, radius_s.clone(), radius_e.clone());
    value
}

pub(crate) fn integrate_ix(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
    //println!("--- test: {:?}", integral_3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone()));
    let value = (d_norm_e.clone() * (phi_e).sin() - d_norm_s.clone() * (phi_s).sin()) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
    + sign_e * (phi_e).cos() * integral_3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
    - sign_s * (phi_s).cos() * integral_3(c.clone(), d_norm_s, radius_s.clone(), radius_e.clone());
    value
}

pub(crate) fn integrate_iy(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
    let value = (d_norm_s.clone() * (phi_s).cos() - d_norm_e.clone() * (phi_e).cos()) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
    + sign_e * (phi_e).sin() * integral_3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
    - sign_s * (phi_s).sin() * integral_3(c.clone(), d_norm_s, radius_s.clone(), radius_e.clone());
    value
}

pub(crate) fn integrate_ixx(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
    let mut angle_difference = phi_e.clone() - phi_s.clone();
    let branch_check = check_for_branch_cut(phi_e.clone(), phi_s.clone(), (radius_s.clone() + radius_e.clone()) / 2. , d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
    if branch_check.get_value().re < 0.0 {
        angle_difference = angle_difference + 2. * PI;
    } else if branch_check.get_value().re > 2. * PI {
        angle_difference = angle_difference - 2. * PI;
    }

    let value = (angle_difference - (phi_e.clone() * 2.).sin() / 2. + (phi_s.clone() * 2. ).sin() / 2. ) * integral_4(c.clone(), radius_s.clone(), radius_e.clone())
    + sign_e.clone() * integral_5(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
    - sign_s.clone() * integral_5(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
    + (-d_norm_s.clone().powi(2) * (phi_s.clone() * 2.).sin() + d_norm_e.clone().powi(2) * (phi_e.clone() * 2.).sin()) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
    + sign_e*d_norm_e.clone()*(phi_e * 2.).cos() * integral_3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
    - sign_s*d_norm_s.clone()*(phi_s * 2.).cos() * integral_3(c.clone(), d_norm_s, radius_s.clone(), radius_e.clone());

    value / 2.
}

pub(crate) fn integrate_iyy(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
    let mut angle_difference = phi_e.clone() - phi_s.clone();
    let branch_check = check_for_branch_cut(phi_e.clone(), phi_s.clone(), (radius_s.clone() + radius_e.clone()) / 2. , d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
    if branch_check.get_value().re < 0.0 {
        angle_difference = angle_difference + 2. * PI;
    } else if branch_check.get_value().re > 2. * PI {
        angle_difference = angle_difference - 2. * PI;
    }

    // println!("--- angle difference: {:?}, i4: {:?}, i5: {:?}", &angle_difference, integral_4(c.clone(), radius_s.clone(), radius_e.clone()), integral_5(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone()));
    let value = (angle_difference + (phi_e.clone() * 2.).sin()/2. - (phi_s.clone() * 2.).sin()/2. ) * integral_4(c.clone(), radius_s.clone(), radius_e.clone())
    + sign_e.clone() * integral_5(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
    - sign_s.clone() * integral_5(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
    + (d_norm_s.clone().powi(2) * (phi_s.clone() * 2.).sin() - d_norm_e.clone().powi(2) * (phi_e.clone() * 2.).sin()) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
    - sign_e*d_norm_e.clone()*(phi_e * 2.).cos() * integral_3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
    + sign_s*d_norm_s.clone()*(phi_s * 2.).cos() * integral_3(c.clone(), d_norm_s, radius_s.clone(), radius_e.clone());

    value / 2.
}

pub(crate) fn integrate_ixy(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
    let value = ((phi_s).sin().powi(2) - (phi_e).sin().powi(2)) * integral_4(c.clone(), radius_s.clone(), radius_e.clone())
    + (d_norm_s.clone().powi(2)*(phi_s.clone() * 2.).cos() - d_norm_e.clone().powi(2)*(phi_e.clone() * 2.).cos()) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
    + sign_e*d_norm_e.clone()*(phi_e * 2.).sin() * integral_3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
    - sign_s*d_norm_s.clone()*(phi_s * 2.).sin() * integral_3(c.clone(), d_norm_s, radius_s.clone(), radius_e.clone());

    value / 2.
}

pub(crate) fn integrate_ixxx(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
    let value = ((phi_e).sin() - (phi_e).sin()*(phi_e).cos().powi(2)) * d_norm_e.clone() * integral_6(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
        - ((phi_s).sin() - (phi_s).sin()*(phi_s).cos().powi(2)) * d_norm_s.clone() * integral_6(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
        + sign_e.clone() * (phi_e).cos() * integral_7(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
        - sign_s.clone() * (phi_s).cos() * integral_7(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
        + ((phi_e).sin()*(phi_e).cos().powi(2) - (phi_e).sin().powi(3) / 3.0) * d_norm_e.clone().powi(3) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
        - ((phi_s).sin()*(phi_s).cos().powi(2) - (phi_s).sin().powi(3) / 3.0) * d_norm_s.clone().powi(3) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
        - sign_e.clone() * (phi_e).sin().powi(2) * (phi_e).cos() * d_norm_e.clone().powi(2) * integral_3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
        + sign_s.clone() * (phi_s).sin().powi(2) * (phi_s).cos() * d_norm_s.clone().powi(2) * integral_3(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
        - sign_e * (phi_e).cos().powi(3) * integral_8(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone()) / 3.0
        + sign_s * (phi_s).cos().powi(3) * integral_8(c.clone(), d_norm_s, radius_s, radius_e) / 3.0;
    value
}

pub(crate) fn integrate_iyyy(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
    let value = ((phi_e).cos()*(phi_e).sin().powi(2) - (phi_e).cos()) * d_norm_e.clone() * integral_6(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
        - ((phi_s).cos()*(phi_s).sin().powi(2) - (phi_s).cos()) * d_norm_s.clone() * integral_6(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
        - sign_e.clone() * (phi_e).sin() * integral_7(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
        + sign_s.clone() * (phi_s).sin() * integral_7(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
        + ((phi_e).cos().powi(3)/3.0 - (phi_e).cos()*(phi_e).sin().powi(2))*d_norm_e.clone().powi(3) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
        - ((phi_s).cos().powi(3)/3.0 - (phi_s).cos()*(phi_s).sin().powi(2))*d_norm_s.clone().powi(3) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
        + sign_e.clone() * (phi_e).cos().powi(2) * (phi_e).sin() * d_norm_e.clone().powi(2) * integral_3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
        - sign_s.clone() * (phi_s).cos().powi(2) * (phi_s).sin() * d_norm_s.clone().powi(2) * integral_3(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
        + sign_e * (phi_e).sin().powi(3) * integral_8(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone()) / 3.0
        - sign_s * (phi_s).sin().powi(3) * integral_8(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone()) / 3.0;
    value
}

pub(crate) fn integrate_ixxy(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
    let value = -(phi_e).cos()*(phi_e).sin().powi(2)*d_norm_e.clone() * integral_6(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
        + (phi_s).cos()*(phi_s).sin().powi(2)*d_norm_s.clone() * integral_6(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
        - ((phi_e).cos().powi(3)/3.0 - (phi_e).cos()*(phi_e).sin().powi(2))*d_norm_e.clone().powi(3) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
        + ((phi_s).cos().powi(3)/3.0 - (phi_s).cos()*(phi_s).sin().powi(2))*d_norm_s.clone().powi(3) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
        - sign_e.clone() * (phi_e).cos().powi(2) * (phi_e).sin() * d_norm_e.clone().powi(2) * integral_3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
        + sign_s.clone() * (phi_s).cos().powi(2) * (phi_s).sin() * d_norm_s.clone().powi(2) * integral_3(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
        - sign_e * (phi_e).sin().powi(3) * integral_8(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone()) / 3.0
        + sign_s * (phi_s).sin().powi(3) * integral_8(c.clone(), d_norm_s, radius_s.clone(), radius_e.clone()) / 3.0;
    value
}

pub(crate) fn integrate_ixyy(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
    let value = (phi_e).sin()*(phi_e).cos().powi(2)*d_norm_e.clone() * integral_6(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
        - (phi_s).sin()*(phi_s).cos().powi(2)*d_norm_s.clone() * integral_6(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
        - ((phi_e).sin()*(phi_e).cos().powi(2) - (phi_e).sin().powi(3) / 3.0)*d_norm_e.clone().powi(3) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
        + ((phi_s).sin()*(phi_s).cos().powi(2) - (phi_s).sin().powi(3) / 3.0)*d_norm_s.clone().powi(3) * integral_1(c.clone(), radius_s.clone(), radius_e.clone())
        + sign_e.clone() * (phi_e).sin().powi(2) * (phi_e).cos() * d_norm_e.clone().powi(2) * integral_3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone())
        - sign_s.clone() * (phi_s).sin().powi(2) * (phi_s).cos() * d_norm_s.clone().powi(2) * integral_3(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone())
        + sign_e * (phi_e).cos().powi(3) * integral_8(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone()) / 3.0
        - sign_s * (phi_s).cos().powi(3) * integral_8(c.clone(), d_norm_s.clone(), radius_s.clone(), radius_e.clone()) / 3.0;
    value
}


fn integral_1(c: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
    if c.get_value().re == 0.0 {
        let val_e = - Dual::one() / radius_e;
        let val_s = - Dual::one() / radius_s;
        val_e - val_s
    } else {
        let val_e = - Dual::one() / (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt();
        let val_s = - Dual::one() / (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt();
        val_e - val_s
    }
}

fn integral_2(c: Dual, d_norm: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
    if d_norm.get_value().re == 0.0 {
        return integral_1(c.clone(), radius_s.clone(), radius_e.clone()) * PI / 2.;
    } else {
        if c.get_value().re == 0.0 {
            let val_e = - (d_norm.clone() / radius_e.clone()).acos() / radius_e.clone() + (radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() / (radius_e.clone() * d_norm.clone());
            let val_s = - (d_norm.clone() / radius_s.clone()).acos() / radius_s.clone() + (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() / (radius_s.clone() * d_norm.clone());

            return val_e - val_s;
        } else {
            let val_e = -(d_norm.clone() / radius_e.clone()).acos() / (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt() + (c.clone() * ((radius_e.clone().powi(2) - d_norm.clone().powi(2)) / (radius_e.clone().powi(2) + c.clone().powi(2))).sqrt() / d_norm.clone() ).atan() / c.clone();
            let val_s = -(d_norm.clone() / radius_s.clone()).acos() / (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt() + (c.clone() * ((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2))).sqrt() / d_norm.clone() ).atan() / c;

            return val_e - val_s;
        }
    }
}

fn integral_3(c: Dual, d_norm: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
    let val_e;
    let val_s;
    if c.get_value().re == 0.0 {
        if d_norm.get_value().re != 0.0 {
            val_e = -(radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() / radius_e.clone() + (((radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + radius_e.clone()) / d_norm.clone()).log();
            val_s = -(radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() / radius_s.clone() + (((radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + radius_s.clone()) / d_norm.clone()).log();
        } else {
            return (radius_e.clone()).log() - (radius_s.clone()).log();
        }
    } else {
        val_e = ((radius_e.clone().powi(2) + c.clone().powi(2)).sqrt() * 2. * (radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + c.clone().powi(2) - d_norm.clone().powi(2) + radius_e.clone().powi(2) * 2.).log() / 2. 
            - ((radius_e.clone().powi(2) - d_norm.clone().powi(2)) / (radius_e.clone().powi(2) + c.clone().powi(2))).sqrt();

        val_s = ((radius_s.clone().powi(2) + c.clone().powi(2)).sqrt() * 2. * (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + c.clone().powi(2) - d_norm.clone().powi(2) + radius_s.clone().powi(2) * 2.).log() / 2.
            - ((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2))).sqrt();
    }
    
    if !val_e.is_finite() || !val_s.is_finite() {
        println!("c.clone() = {:?}, \nd = {:?}, \nr = {:?}, \n{:?}", c.clone(), d_norm, radius_s.clone(), radius_e.clone());

        println!("val e = {:?}", val_e);
        println!("val s = {:?}", val_s);

        let a1 = (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt() * 2.;
        let a2 = (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt();
        let a22 = radius_s.clone().powi(2) - d_norm.clone().powi(2);
        let a3= c.clone().powi(2) - d_norm.clone().powi(2) + radius_s.clone().powi(2) * 2.;
        let a4 = radius_s.clone().powi(2) - d_norm.clone().powi(2);
        let a5 = radius_s.clone().powi(2) + c.clone().powi(2);
        let a6 = a4.clone() / a5.clone();
        let a7 = a6.sqrt();
        
        println!("0: {:?}", a22);

        println!("1: {:?}", a1);
        println!("2: {:?}", a2);
        println!("3: {:?}", &a1 * &a2);
        println!("4: {:?}", a3);
        println!("5: {:?}", a1.clone() * a2.clone() + a3.clone());
        println!("6: {:?}", (a1.clone() * a2.clone() + a3).log());
        println!("7: {:?}", a4);
        println!("7: {:?}", a5);
        println!("7: {:?}", a6);
        println!("7: {:?}", a7);
        
        panic!("error with i3");
    }

    return val_e - val_s;
}

fn integral_4(c: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
    if c.get_value().re == 0.0 {
        return radius_e.clone() - radius_s;
    } else {
        let val_e = (radius_e.clone().powi(2) + c.clone().powi(2) * 2.) / (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt();
        let val_s = (radius_s.clone().powi(2) + c.clone().powi(2) * 2.) / (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt();
        return val_e - val_s;
    }
}

fn integral_5(c: Dual, d_norm: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
    let val_e;
    let val_s;
    if d_norm.get_value().re == 0.0 {
        return integral_4(c.clone(), radius_s.clone(), radius_e.clone()) * PI / 2.;
    } else if d_norm.get_value().re < 1e-7 {
        // if d is very small
        if c.get_value().re == 0.0 {
            val_e = radius_e.clone() * (d_norm.clone() / radius_e.clone()).acos() - d_norm.clone() * (((radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + radius_e.clone()) / d_norm.clone()).log();
            val_s = radius_s.clone() * (d_norm.clone() / radius_s.clone()).acos() - d_norm.clone() * (((radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + radius_s.clone()) / d_norm.clone()).log();
        } else if c.get_value().re < 1e-8 {
            let temp_val_e = (radius_e.clone().powi(2) - d_norm.clone().powi(2)) / (radius_e.clone().powi(2) + c.clone().powi(2));
            let temp_val_s = (radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2));

            // use taylor expansion to approximate atanh
            val_e = -c.clone() * 2. * (c.clone() * ((radius_e.clone().powi(2) - d_norm.clone().powi(2)) / (radius_e.clone().powi(2) + c.clone().powi(2))).sqrt() / d_norm.clone() ).atan() 
            + (radius_e.clone().powi(2) + c.clone().powi(2) * 2.) * (d_norm.clone() / radius_e.clone()).acos() / (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt()
            - d_norm.clone() * (temp_val_e.clone().powf(0.5) + temp_val_e.clone().powf(1.5) + temp_val_e.clone().powf(2.5)); 
            
            val_s = -c.clone() * 2. * (c.clone() * ((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2))).sqrt() / d_norm.clone() ).atan() 
            + (radius_s.clone().powi(2) + c.clone().powi(2) * 2.) * (d_norm.clone() / radius_s.clone()).acos() / (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt()
            - d_norm.clone() * (temp_val_s.clone().powf(0.5) + temp_val_s.clone().powf(1.5) + temp_val_s.clone().powf(2.5));

        } else {
            val_e = -c.clone() * 2. * (c.clone() * ((radius_e.clone().powi(2) - d_norm.clone().powi(2)) / (radius_e.clone().powi(2) + c.clone().powi(2))).sqrt() / d_norm.clone() ).atan() 
            + (radius_e.clone().powi(2) + c.clone().powi(2) * 2.) * (d_norm.clone() / radius_e.clone()).acos() / (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt() 
            - d_norm.clone() * (((radius_e.clone().powi(2) - d_norm.clone().powi(2)) / (radius_e.clone().powi(2) + c.clone().powi(2))).sqrt()).atanh();
            val_s = -c.clone() * 2. * (c.clone() * ((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2))).sqrt() / d_norm.clone() ).atan() 
            + (radius_s.clone().powi(2) + c.clone().powi(2) * 2.) * (d_norm.clone() / radius_s.clone()).acos() / (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt() 
            - d_norm.clone() * (((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2))).sqrt()).atanh();
        }
    } else {
        if c.get_value().re == 0.0 {
            val_e = radius_e.clone() * (d_norm.clone() / radius_e.clone()).acos();
            val_s = radius_s.clone() * (d_norm.clone() / radius_s.clone()).acos();
        } else {
            val_e = -c.clone() * 2. * (c.clone() * ((radius_e.clone().powi(2) - d_norm.clone().powi(2)) / (radius_e.clone().powi(2) + c.clone().powi(2))).sqrt() / d_norm.clone() ).atan() 
            + (radius_e.clone().powi(2) + c.clone().powi(2) * 2.) * (d_norm.clone() / radius_e.clone()).acos() / (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt() 
            - d_norm.clone() * (((radius_e.clone().powi(2) - d_norm.clone().powi(2)) / (radius_e.clone().powi(2) + c.clone().powi(2))).sqrt()).atanh();
            val_s = -c.clone() * 2. * (c.clone() * ((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2))).sqrt() / d_norm.clone() ).atan() 
            + (radius_s.clone().powi(2) + c.clone().powi(2) * 2.) * (d_norm.clone() / radius_s.clone()).acos() / (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt() 
            - d_norm.clone() * (((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2))).sqrt()).atanh();
        }
    }
    
    if !val_e.is_finite() || !val_s.is_finite() {
        println!("c = {:?},\nd = {:?},\nr = [\n{:?}, \n{:?}]", c.clone(), d_norm, radius_s.clone(), radius_e.clone());
        println!("{:?}", val_e);
        println!("{:?}", val_s);
        println!("a: {:?}", (c.clone() * ((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2))).sqrt() / d_norm.clone() ).atan());
        println!("b: {:?}", (d_norm.clone() / radius_s.clone()).acos());
        println!("b2: {:?}", d_norm.clone() / radius_s.clone());
        println!("d: {:?}", (((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2))).sqrt()).atanh());
        println!("d2: {:?}", ((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2))).sqrt());
        
        
        panic!("error with i5");
    }

    return val_e - val_s;
}

fn integral_6(c: Dual, _d_norm: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
    if c.get_value().re == 0.0 {
        return radius_e.clone() - radius_s;
    } else {
        let val_e = (radius_e.clone().powi(2) + c.clone().powi(2) * 2.) / (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt();
        let val_s = (radius_s.clone().powi(2) + c.clone().powi(2) * 2.) / (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt();
        return val_e - val_s;
    }
}

fn integral_7(c: Dual, d_norm: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
    let val_s;
    let val_e;
    if c.get_value().re == 0.0 {
        val_e = radius_e.clone() * (radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() / 2. - d_norm.clone().powi(2) * ((radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + radius_e).log() / 2.;
        val_s = radius_s.clone() * (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() / 2. - d_norm.clone().powi(2) * ((radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + radius_s.clone()).log() / 2.;
    } else {
        let r_e_square = radius_e.powi(2);
        
        let c_square = c.clone().powi(2);
        let d_square = d_norm.clone().powi(2);
        
        val_e = (r_e_square.clone() + c_square.clone() * 3.0) * (r_e_square.clone() - d_square.clone()).sqrt() / ((r_e_square.clone() + c_square.clone()).sqrt() * 2.)
            - (c_square.clone() * 3.0 + d_square.clone()) * (c_square.clone() - d_square.clone() + r_e_square.clone() * 2. + ((r_e_square.clone() + c_square.clone()) * (r_e_square - d_square.clone())).sqrt() * 2.).log() / 4.0;
        
        let r_s_square = radius_s.powi(2);
        val_s = (r_s_square.clone() + c_square.clone() * 3.0) * (r_s_square.clone() - d_square.clone()).sqrt() / ((r_s_square.clone() + c_square.clone()).sqrt() * 2.)
            - (c_square.clone() * 3.0 + d_square.clone()) * (c_square.clone() - d_square.clone() + r_s_square.clone() * 2. + ((r_s_square.clone() + c_square) * (r_s_square - d_square)).sqrt() * 2.).log() / 4.0;
        
    }
    return val_e - val_s;
}

fn integral_8(c: Dual, d_norm: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
    let val_s;
    let val_e;

    let d_square = d_norm.clone().powi(2);
    if c.get_value().re == 0.0 {
        val_e = (d_square.clone() / radius_e.clone() + radius_e.clone() / 2.) * (radius_e.clone().powi(2) - d_square.clone()).sqrt() - d_square.clone() * 3.0 * ((radius_e.clone().powi(2) - d_square.clone()).sqrt() + radius_e).log()/ 2.;
        val_s = (d_square.clone() / radius_s.clone() + radius_s.clone() / 2.) * (radius_s.clone().powi(2) - d_square.clone()).sqrt() - d_square.clone() * 3.0 * ((radius_s.clone().powi(2) - d_square).sqrt() + radius_s.clone()).log()/ 2.;
    } else {
        let c_square = c.clone().powi(2);
        val_e = (radius_e.clone().powi(2) - d_square.clone()).sqrt() * (c_square.clone() * 3.0 + d_square.clone() * 2. + radius_e.clone().powi(2)) / ((radius_e.clone().powi(2) + c_square.clone()).sqrt() * 2.)
            - (c_square.clone() + d_square.clone()) * 0.75 * (((radius_e.clone().powi(2) + c_square.clone()) * (radius_e.clone().powi(2) - d_square.clone())).sqrt() * 2. + c_square.clone() - d_square.clone() + radius_e.clone().powi(2) * 2.).log();
        
        val_s = (radius_s.clone().powi(2) - d_square.clone()).sqrt() * (c_square.clone() * 3.0 + d_square.clone() * 2. + radius_s.clone().powi(2)) / ((radius_s.clone().powi(2) + c_square.clone()).sqrt() * 2.)
            - (c_square.clone() + d_square.clone()) * 0.75 * (((radius_e.clone().powi(2) + c_square.clone()) * (radius_s.clone().powi(2) - d_square.clone())).sqrt() * 2. + c_square - d_square + radius_s.powi(2) * 2.).log();
    }
    return val_e - val_s;
}

// integrals for singular function
// pub(crate) fn integrate_i7(phi_e: Dual, phi_s: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
//     if d_norm_s == 0.0 && d_norm_e == 0.0 {
//         let value = sign_e*(phi_e).cos() * integral_s2(d_norm_e.clone(), radius_s.clone(), radius_e.clone())
//         - sign_s*(phi_s).cos() * integral_s2(d_norm_s, radius_s.clone(), radius_e.clone());
//         return value;
//     } else {
//         let value = (d_norm_e * (phi_e).sin() - d_norm_s * (phi_s).sin()) * integral_s1(radius_s.clone(), radius_e.clone())
//             + sign_e*(phi_e).cos() * integral_s2(d_norm_e.clone(), radius_s.clone(), radius_e.clone())
//             - sign_s*(phi_s).cos() * integral_s2(d_norm_s, radius_s.clone(), radius_e.clone());
//         return value;
//     }
// }

// pub(crate) fn integrate_i8(phi_e: Dual, phi_s: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
//     if d_norm_s == 0.0 && d_norm_e == 0.0 {
//         let value = sign_e*(phi_e).sin() * integral_s2(d_norm_e.clone(), radius_s.clone(), radius_e.clone())
//         - sign_s*(phi_s).sin() * integral_s2(d_norm_s, radius_s.clone(), radius_e.clone());
//         return value;
//     } else {
//         let value = - (d_norm_e * (phi_e).cos() - d_norm_s * (phi_s).cos()) * integral_s1(radius_s.clone(), radius_e.clone())
//             + sign_e*(phi_e).sin() * integral_s2(d_norm_e.clone(), radius_s.clone(), radius_e.clone())
//             - sign_s*(phi_s).sin() * integral_s2(d_norm_s, radius_s.clone(), radius_e.clone());
//         return value;
//     }
// }

// pub(crate) fn integrate_i9(phi_e: Dual, phi_s: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
//     if d_norm_s == 0.0 && d_norm_e == 0.0 {
//         let mut angle_difference = phi_e - phi_s;
//         let branch_check = check_for_branch_cut(phi_e, phi_s, (radius_s.clone() + radius_e.clone()) / 2. , d_norm_e.clone(), d_norm_s, sign_e, sign_s);
//         if branch_check < 0.0 {
//             angle_difference = angle_difference + 2. * PI;
//         } else if branch_check > 2. * PI {
//             angle_difference = angle_difference - 2. * PI;
//         }
//         let value = (angle_difference - sin(2.* phi_e)/2. + sin(phi_s * 2.)/2.) * integral_s3(radius_s.clone(), radius_e.clone())
//             + integral_s4(d_norm_e.clone(), radius_s.clone(), radius_e.clone())
//             - integral_s4(d_norm_s, radius_s.clone(), radius_e.clone());
//         return value / 2.;
//     } else {
//         let mut angle_difference = phi_e - phi_s;
//         let branch_check = check_for_branch_cut(phi_e, phi_s, (radius_s.clone() + radius_e.clone()) / 2. , d_norm_e.clone(), d_norm_s, sign_e, sign_s);
//         if branch_check < 0.0 {
//             angle_difference = angle_difference + 2. * PI;
//         } else if branch_check > 2. * PI {
//             angle_difference = angle_difference - 2. * PI;
//         }
//         let value = (angle_difference - sin(2.* phi_e)/2. + sin(phi_s * 2.)/2.) * integral_s3(radius_s.clone(), radius_e.clone())
//             + integral_s4(d_norm_e.clone(), radius_s.clone(), radius_e.clone())
//             - integral_s4(d_norm_s, radius_s.clone(), radius_e.clone())
//             + d_norm_e*(phi_e * 2.).cos() * integral_s2(d_norm_e.clone(), radius_s.clone(), radius_e.clone())
//             - d_norm_s*(phi_s * 2.).cos() * integral_s2(d_norm_s, radius_s.clone(), radius_e.clone())
//             + (d_norm_e.clone().powi(2) * sin(phi_e * 2.) - d_norm_s.clone().powi(2) * (phi_s * 2.).sin()) * integral_s1(radius_s.clone(), radius_e.clone());
//         return value / 2.;
//     }
// }

// pub(crate) fn integrate_i10(phi_e: Dual, phi_s: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
//     if d_norm_s == 0.0 && d_norm_e == 0.0 {
//         let mut angle_difference = phi_e - phi_s;
//         let branch_check = check_for_branch_cut(phi_e, phi_s, (radius_s.clone() + radius_e.clone()) / 2. , d_norm_e.clone(), d_norm_s, sign_e, sign_s);
//         if branch_check < 0.0 {
//             angle_difference = angle_difference + 2. * PI;
//         } else if branch_check > 2. * PI {
//             angle_difference = angle_difference - 2. * PI;
//         }
//         let value = (angle_difference + sin(2.* phi_e)/2. - sin(phi_s * 2.)/2.) * integral_s3(radius_s.clone(), radius_e.clone())
//             + integral_s4(d_norm_e.clone(), radius_s.clone(), radius_e.clone())
//             - integral_s4(d_norm_s, radius_s.clone(), radius_e.clone());
//         return value / 2.;
//     } else {
//         let mut angle_difference = phi_e - phi_s;
//         let branch_check = check_for_branch_cut(phi_e, phi_s, (radius_s.clone() + radius_e.clone()) / 2. , d_norm_e.clone(), d_norm_s, sign_e, sign_s);
//         if branch_check < 0.0 {
//             angle_difference = angle_difference + 2. * PI;
//         } else if branch_check > 2. * PI {
//             angle_difference = angle_difference - 2. * PI;
//         }
//         let value = (angle_difference + sin(2.* phi_e)/2. - sin(phi_s * 2.)/2.) * integral_s3(radius_s.clone(), radius_e.clone())
//             + integral_s4(d_norm_e.clone(), radius_s.clone(), radius_e.clone())
//             - integral_s4(d_norm_s, radius_s.clone(), radius_e.clone())
//             + d_norm_e*(phi_e * 2.).cos() * integral_s2(d_norm_e.clone(), radius_s.clone(), radius_e.clone())
//             - d_norm_s*(phi_s * 2.).cos() * integral_s2(d_norm_s, radius_s.clone(), radius_e.clone())
//             - (d_norm_e.clone().powi(2) * sin(phi_e * 2.) - d_norm_s.clone().powi(2) * (phi_s * 2.).sin()) * integral_s1(radius_s.clone(), radius_e.clone());
//         return value / 2.;
//     }
// }

// pub(crate) fn integrate_i11(phi_e: Dual, phi_s: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
//     if d_norm_s == 0.0 && d_norm_e == 0.0 {
//         let value = - (((phi_e).sin()).powi(2) - ((phi_s).sin()).powi(2)) * integral_s3(radius_s.clone(), radius_e.clone());
//         return value / 2.;
//     } else {
//         let value = -(d_norm_e.clone().powi(2)*(phi_e * 2.).cos() - d_norm_s.clone().powi(2)*(phi_s * 2.).cos()) * integral_s1(radius_s.clone(), radius_e.clone())
//             - (((phi_e).sin()).powi(2) - ((phi_s).sin()).powi(2)) * integral_s3(radius_s.clone(), radius_e.clone())
//             + sign_e * d_norm_e * (phi_e * 2.).sin() * integral_s2(d_norm_e.clone(), radius_s.clone(), radius_e.clone())
//             - sign_s * d_norm_s * (phi_s * 2.).sin() * integral_s2(d_norm_s, radius_s.clone(), radius_e.clone());
//         return  value / 2.;
//     }
// }

// fn integral_s1(radius_s: Dual, radius_e: Dual) -> Dual {
//     1. / radius_e.clone() - 1. / radius_s
// }

// fn integral_s2(d_norm: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
//     if d_norm.clone() == 0.0 {
//         return radius_e.clone() - radius_s;
//     } else {
//         let val_e = sqrt(radius_e.clone().powi(2) - d_norm.clone().powi(2)) - d_norm.clone() * atan(sqrt(radius_e.clone().powi(2) - d_norm.clone().powi(2)) / d_norm);
//         let val_s = sqrt(radius_s.clone().powi(2) - d_norm.clone().powi(2)) - d_norm.clone() * atan(sqrt(radius_s.clone().powi(2) - d_norm.clone().powi(2)) / d_norm);
//         return val_e - val_s;
//     }
// }

// fn integral_s3(radius_s: Dual, radius_e: Dual) -> Dual {
//     (radius_e.clone().powi(2) - radius_s.clone().powi(2)) / 2.
// }

// fn integral_s4(d_norm: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
//     if d_norm.clone() == 0.0 {
//         return integral_s3(radius_s.clone(), radius_e.clone()) * PI / 2.;
//     } else {
//         let val_e = -d_norm.clone() / 2. * sqrt(radius_e.clone().powi(2) - d_norm.clone().powi(2)) + radius_e.clone().powi(2) / 2. * acos(d_norm.clone() / radius_e.clone());
//         let val_s = -d_norm.clone() / 2. * sqrt(radius_s.clone().powi(2) - d_norm.clone().powi(2)) + radius_s.clone().powi(2) / 2. * acos(d_norm.clone() / radius_s.clone());
//         return val_e - val_s;
//     }
// }



// integrals for Greens function
pub(crate) fn integrate_j0(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual{
    let mut angle_difference = phi_e.clone() - phi_s.clone();
    let branch_check = check_for_branch_cut(phi_e, phi_s, (radius_s.clone() + radius_e.clone()) / 2. , d_norm_e.clone(), d_norm_s.clone(), sign_e.clone(), sign_s.clone());
    if branch_check.get_value().re < 0.0 {
        angle_difference = angle_difference + 2. * PI;
    } else if branch_check.get_value().re > 2. * PI {
        angle_difference = angle_difference - 2. * PI;
    }

    let value = angle_difference * integral_j1(c.clone(), radius_s.clone(), radius_e.clone()) 
    + sign_e * integral_j2(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone()) 
    - sign_s * integral_j2(c.clone(), d_norm_s , radius_s.clone(), radius_e.clone());
    value
}

pub(crate) fn integrate_jx(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual{

    let value = (d_norm_e.clone() * (phi_e).sin() - d_norm_s.clone() * (phi_s).sin()) * integral_j1(c.clone(), radius_s.clone(), radius_e.clone()) 
    + sign_e * (phi_e).cos()* integral_j3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone()) 
    - sign_s * (phi_s).cos() * integral_j3(c.clone(), d_norm_s , radius_s.clone(), radius_e.clone());
    value
}

pub(crate) fn integrate_jy(phi_e: Dual, phi_s: Dual, c: Dual, radius_e: Dual, radius_s: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual{

    let value = - (d_norm_e.clone() * (phi_e).cos() - d_norm_s.clone() * (phi_s).cos()) * integral_j1(c.clone(), radius_s.clone(), radius_e.clone()) 
    + sign_e * (phi_e).sin()* integral_j3(c.clone(), d_norm_e.clone(), radius_s.clone(), radius_e.clone()) 
    - sign_s * (phi_s).sin() * integral_j3(c.clone(), d_norm_s , radius_s.clone(), radius_e.clone());
    value
}

fn integral_j1(c: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
    let val;
    if c.get_value().re == 0.0 {
        val = radius_e.clone() - radius_s.clone();
    } else {
        let val_e = (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt();
        let val_s = (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt();
        val = val_e - val_s;
    }
    if !val.is_finite() {
        println!("j1 cannot be integrated, rs: {:?}, re: {:?}, c: {:?}", radius_s.clone(), radius_e, c);
    }
    val
}

pub fn integral_j2(c: Dual, d_norm: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
    let val_e;
    let val_s;

    if c.get_value().re.abs() < 1e-15 {
        if d_norm.get_value().re == 0.0  {
            return integral_j1(c.clone(), radius_s.clone(), radius_e.clone()) * PI / 2.;
        } else if d_norm.get_value().re.abs() < 1e-8 {
            let temp_val_e = -((radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() - radius_e.clone()) / ((radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + radius_e.clone());
            let temp_val_s = -((radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() - radius_s.clone()) / ((radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + radius_s.clone());

            // aproximate log using its taylor expansion at 1
            val_e = radius_e.clone() * (d_norm.clone() / radius_e.clone()).acos()
                + d_norm.clone() / 2. * ((temp_val_e.clone() - 1.) - (temp_val_e.clone() - 1.).powi(2) / 2. + (temp_val_e.clone() - 1.).powi(3) / 3. - (temp_val_e.clone() - 1.).powi(4) / 4.);
            val_s = radius_s.clone() * (d_norm.clone() / radius_s.clone()).acos()
                + d_norm.clone() / 2. * ((temp_val_s.clone() - 1.) - (temp_val_s.clone() - 1.).powi(2) / 2. + (temp_val_s.clone() - 1.).powi(3) / 3. - (temp_val_s.clone() - 1.).powi(4) / 4.);
        } else {
            val_e = radius_e.clone() * (d_norm.clone() / radius_e.clone()).acos()
                + d_norm.clone() / 2. * (-((radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() - radius_e.clone()) / ((radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + radius_e.clone())).log();
            val_s = radius_s.clone() * (d_norm.clone() / radius_s.clone()).acos()
                + d_norm.clone() / 2. * (-((radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() - radius_s.clone()) / ((radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + radius_s.clone())).log();
        }
    } else {
        if d_norm.get_value().re == 0.0 {
            return integral_j1(c.clone(), radius_s.clone(), radius_e.clone()) * PI / 2.;
        } else {
            val_e = (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt() * (d_norm.clone() / radius_e.clone()).acos()
            - c.clone() * (c.clone() * ((radius_e.clone().powi(2) - d_norm.clone().powi(2)) / radius_e.clone().powi(2)).sqrt() / (c.clone().powi(2) + d_norm.clone().powi(2)).sqrt()).asin() 
            - taylor_expansion_for_atanh(radius_e.clone(), c.clone(), d_norm.clone());


            // if d_norm.value.re == radius_s.value.re {
            //     println!("d = {:?}\nr_s = {:?}\nr_e = {:?}\nc = {:?}", d_norm, radius_s, radius_e, c);
            //     panic!("testing stop");
            // }
            if !val_e.is_finite() {
                println!("error in computing j2 end, \n{:?}, \n{:?}, \n{:?}", (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt() * (d_norm.clone() / radius_e.clone()).acos(), 
                    c.clone() * (c.clone() * ((radius_e.clone().powi(2) - d_norm.clone().powi(2)) / radius_e.clone().powi(2)).sqrt() / (c.clone().powi(2) + d_norm.clone().clone().powi(2)).sqrt()).asin(), 
                    d_norm.clone() * (((radius_e.clone().powi(2) - d_norm.clone().powi(2)) / (radius_e.clone().powi(2) + c.clone().powi(2))).sqrt()).atan());
                    println!("c: {:?}, d: {:?}, radius: [{:?}, {:?}]", c.clone(), d_norm, radius_s.clone(), radius_e.clone());
                    panic!("something is not finite")
            }
            val_s = (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt() * (d_norm.clone() / radius_s.clone()).acos()
            - c.clone() * (c.clone() * ((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / radius_s.clone().powi(2)).sqrt() / (c.clone().powi(2) + d_norm.clone().powi(2)).sqrt()).asin() 
            - taylor_expansion_for_atanh(radius_s.clone(), c.clone(), d_norm.clone());

            if !val_s.is_finite() {
                println!("error in computing j2 start, {:?}, {:?}, {:?}", (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt() * (d_norm.clone() / radius_s.clone()).acos(), 
                c.clone() * (c.clone() * ((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / radius_s.clone().powi(2)).sqrt() / (c.clone().powi(2) + d_norm.clone().powi(2)).sqrt()).asin(), 
                d_norm.clone() * (((radius_s.clone().powi(2) - d_norm.clone().powi(2)) / (radius_s.clone().powi(2) + c.clone().powi(2))).sqrt()).atan());
                println!("c: {:?}, d: {:?}, radius: [{:?}, {:?}]", c.clone(), d_norm, radius_s.clone(), radius_e.clone());
                println!("sqrt = {:?}, acos = {:?}", (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt(), (d_norm.clone() / radius_s.clone()).acos());
                panic!("something is not finite")
            }
        }
    }

    if !val_e.is_finite() || !val_s.is_finite() {
        println!("c = {:?}, \nd = {:?}, \nr = {:?}, \n{:?}", c.clone(), d_norm, radius_s.clone(), radius_e.clone());

        panic!("error with j2");
    }

    return val_e - val_s;
}

fn taylor_expansion_for_atanh(r: Dual, c: Dual, d: Dual) -> Dual {
    let val = ((r.clone().powi(2) - d.clone().powi(2)) / (r.clone().powi(2) + c.clone().powi(2))).sqrt();
    // if val.get_value().re == 1.0 {
    //     let a = r.clone().powi(2);
    //     let b = d.clone().powi(2);
    //     let c = c.clone().powi(2);

    //     let e1 = b / a.clone();
    //     let e2 = c / a;
    //     let v = ( (e2.clone() - e1.clone() + 2.) / (e1 + e2) ).log() / 2.;
    //     return v;
    // } else {
    //     return d * (val).atanh();
    // }

    return d * (val.clone() + val.clone().powi(3) / 3. + val.clone().powi(5) / 5.);


}

fn integral_j3(c: Dual, d_norm: Dual, radius_s: Dual, radius_e: Dual) -> Dual {
    let val_e;
    let val_s;
    if c.get_value().re.abs() <= 1e-8 {
        if d_norm.get_value().re == 0.0 {
            val_e = radius_e.clone().powi(2);
            val_s = radius_s.clone().powi(2);
        } else if d_norm.get_value().re.abs() <= 1e-8 {
            let temp_val_e = radius_e.clone() - (radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt();
            let temp_val_s = radius_s.clone() - (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt();

            // use taylor expansion to approximate log
            val_e = radius_e.clone() * (radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() 
                + d_norm.clone().powi(2) * ((temp_val_e.clone() - 1.) - (temp_val_e.clone() - 1.).powi(2) / 2. + (temp_val_e.clone() - 1.).powi(3) / 3. - (temp_val_e - 1.).powi(4) / 4.);
            val_s = radius_s.clone() * (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() 
                + d_norm.clone().powi(2) * ((temp_val_s.clone() - 1.) - (temp_val_s.clone() - 1.).powi(2) / 2. + (temp_val_s.clone() - 1.).powi(3) / 3. - (temp_val_s.clone() - 1.).powi(4) / 4.);
        } else {
            val_e = radius_e.clone() * (radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + d_norm.clone().powi(2) * ((-radius_e.clone() + (radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt()).abs()).log();
            val_s = radius_s.clone() * (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + d_norm.clone().powi(2) * ((-radius_s.clone() + (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt()).abs()).log();
        }
    } else if c.get_value().re.abs() < 1e-8 {
        
        // use taylor expansion to approximate log
        let temp_val_e = (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt() -  (radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt();
        let temp_val_s = (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt() -  (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt();

        let log_temp_val_e = (temp_val_e.clone() - 1.) - (temp_val_e.clone() - 1.).powi(2) / 2. + (temp_val_e.clone() - 1.).powi(3) / 3. - (temp_val_e - 1.).powi(4) / 4.;
        let log_temp_val_s = (temp_val_s.clone() - 1.) - (temp_val_s.clone() - 1.).powi(2) / 2. + (temp_val_s.clone() - 1.).powi(3) / 3. - (temp_val_s - 1.).powi(4) / 4.;

        val_e = (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt() * (radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + (c.clone().powi(2) + d_norm.clone().powi(2)) * log_temp_val_e;
        val_s = (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt() * (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + (c.clone().powi(2) + d_norm.clone().powi(2)) * log_temp_val_s;
    } else {
        val_e = (radius_e.clone().powi(2) + c.clone().powi(2)).sqrt() * (radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + (c.clone().powi(2) + d_norm.clone().powi(2)) * ((radius_e.clone().powi(2) + c.clone().powi(2)).sqrt() -  (radius_e.clone().powi(2) - d_norm.clone().powi(2)).sqrt()).log();
        val_s = (radius_s.clone().powi(2) + c.clone().powi(2)).sqrt() * (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt() + (c.clone().powi(2) + d_norm.clone().powi(2)) * ((radius_s.clone().powi(2) + c.clone().powi(2)).sqrt() -  (radius_s.clone().powi(2) - d_norm.clone().powi(2)).sqrt()).log();
    }

    if !val_e.is_finite() || !val_s.is_finite() {
        panic!("error with j3");
    }
    return (val_e - val_s) / 2. ;
}

fn check_for_branch_cut(phi_e: Dual, phi_s: Dual, radius: Dual, d_norm_e: Dual, d_norm_s: Dual, sign_e: Dual, sign_s: Dual) -> Dual {
    let start_angle;
    if d_norm_s.get_value().re == 0.0 {
        start_angle = phi_s + sign_s * PI / 2.;
    } else {
        start_angle = phi_s + sign_s * (d_norm_s / radius.clone()).acos();
    }
    
    let end_angle;
    if d_norm_e.get_value().re == 0.0 {
        end_angle = phi_e + sign_e * PI / 2.;
    } else {
        end_angle = phi_e + sign_e * (d_norm_e / radius).acos();
    }
    //println!("end angle: {:?}, start angle: {:?}", &end_angle, &start_angle);
    return end_angle - start_angle
}


// ------------------ integrals for geometric.clone() integral -----------------------
// pub(crate) fn geometric_0(theta_2: Dual, theta_end: Dual) -> Dual {
//     let val_e = sin(theta_end.clone() - theta_2.clone()) - sin(2. * theta_2.clone()) * log(tan((theta_end.clone() + theta_2.clone()) / 2.)) / 2.;
//     let val_s = sin(- theta_2.clone()) - sin(2. * theta_2.clone()) * log(tan(theta_2.clone() / 2.)) / 2.;
//     val_e - val_s
// }

pub(crate) fn geometric_xx(theta_2: Dual, theta_end: Dual) -> Dual {
    let val_e = (theta_end.clone() - theta_2.clone()).cos() + (theta_2.clone()).cos().powi(2) * (((theta_end.clone() + theta_2.clone()) / 2.).tan()).log();
    let val_s = (- theta_2.clone()).cos() + (theta_2.clone()).cos().powi(2) * (((theta_2.clone()) / 2.).tan()).log();
    val_e - val_s
}

pub(crate) fn geometric_yy(theta_2: Dual, theta_end: Dual) -> Dual {
    let val_e = -(theta_end.clone() - theta_2.clone()).cos() + (theta_2.clone()).sin().powi(2) * (((theta_end.clone() + theta_2.clone()) / 2.).tan()).log();
    let val_s = -(- theta_2.clone()).cos() + (theta_2.clone()).sin().powi(2) * (((theta_2.clone()) / 2.).tan()).log();
    val_e - val_s
}

pub(crate) fn geometric_xxy(theta_2: Dual, theta_end: Dual) -> Dual {
    let val_e = -((theta_2.clone()).cos() + (theta_2.clone() * 3.).cos() * 3.) * 2. * ((theta_2.clone()).cos() - (theta_2.clone()).sin()*(theta_end.clone()/2.).tan()).atanh()
        + ((theta_end.clone() * 2. - theta_2.clone()).sin() * 2. + (theta_2.clone()).sin() + (theta_2.clone() * 3.).sin() * 3.) / (theta_end.clone() + theta_2.clone()).sin();
    let val_s = -((theta_2.clone()).cos() + (theta_2.clone() * 3.).cos() * 3.) * ((theta_2.clone()).cos()).atanh() * 2.
        + (( - theta_2.clone()).sin() * 2. + (theta_2.clone()).sin() + (theta_2.clone() * 3.).sin() * 3.) / (theta_2.clone()).sin();
    (val_e - val_s) / 4.
}

pub(crate) fn geometric_xyy(theta_2: Dual, theta_end: Dual) -> Dual {
    let val_e = -((theta_2.clone()).sin() - (theta_2.clone() * 3.).sin() * 3.) * 2. * ((theta_2.clone()).cos() - (theta_2.clone()).sin()*(theta_end.clone()/2.).tan()).atanh()
        - ((theta_end.clone() * 2. - theta_2.clone()).cos() * 2. + (theta_2.clone()).cos() - (theta_2.clone() * 3.).cos() * 3.) / (theta_end.clone() + theta_2.clone()).sin();
    let val_s = -((theta_2.clone()).sin() * 2. - (theta_2.clone() * 3.).sin() * 3.) * ((theta_2.clone()).cos()).atanh()
        - (( - theta_2.clone()).cos() * 2. + (theta_2.clone()).cos() - (theta_2.clone() * 3.).cos() * 3.) / (theta_2.clone()).sin();
    (val_e - val_s) / 4.
}

pub(crate) fn geometric_xxx(theta_2: Dual, theta_end: Dual) -> Dual {
    let val_e = -(theta_end.clone() - theta_2.clone() * 2.).cos() - (theta_2.clone()).cos() * 6. *(theta_2.clone()).sin().powi(2) * ((theta_2.clone()).cos() - (theta_2.clone()).sin()*(theta_end.clone()/2.).tan()).atanh()
        + (theta_2.clone()).sin().powi(3) / (theta_end.clone() + theta_2.clone()).sin();
    let val_s = -(-theta_2.clone() * 2.).cos() - (theta_2.clone()).cos() * 6. * (theta_2.clone()).sin().powi(2)*((theta_2.clone()).cos()).atanh()
        + (theta_2.clone()).sin().powi(3) / (theta_2.clone()).sin();
    val_e - val_s
}

pub(crate) fn geometric_yyy(theta_2: Dual, theta_end: Dual) -> Dual {
    let val_e = -(theta_end.clone() - theta_2.clone() * 2.).sin() - (theta_2.clone()).cos().powi(2) * 6. * (theta_2.clone()).sin()*((theta_2.clone()).cos() - (theta_2.clone()).sin()*(theta_end.clone()/2.).tan()).atanh()
        - (theta_2.clone()).cos().powi(3) / (theta_end.clone() + theta_2.clone()).sin();
    let val_s = -(-theta_2.clone() * 2.).sin() - (theta_2.clone()).cos().powi(2) * 6. * (theta_2.clone()).sin()*((theta_2.clone()).cos()).atanh()
        - (theta_2.clone()).cos().powi(3) / (theta_2.clone()).sin();
    val_e - val_s
}
