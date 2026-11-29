package org.firstinspires.ftc.teamcode;

import com.qualcomm.robotcore.hardware.DcMotor;
import com.qualcomm.robotcore.hardware.HardwareMap;
import com.qualcomm.robotcore.util.Range;

/** Shared motor setup for WallE: driving by hand, and following an object with the webcam. */
public class WallEDrive {
    private final DcMotor frontLeft;
    private final DcMotor backLeft;
    private final DcMotor frontRight;
    private final DcMotor backRight;

    public WallEDrive(HardwareMap hardwareMap) {
        frontLeft = hardwareMap.get(DcMotor.class, "fl");
        backLeft = hardwareMap.get(DcMotor.class, "bl");
        frontRight = hardwareMap.get(DcMotor.class, "fr");
        backRight = hardwareMap.get(DcMotor.class, "br");

        // Preserve original WallE directions. Change here if physical wiring differs.
        configure(frontLeft);
        configure(backLeft);
        configure(frontRight);
        configure(backRight);
        stop();
    }

    public void tank(double left, double right) {
        left = clean(left);
        right = clean(right);
        frontLeft.setPower(left);
        backLeft.setPower(left);
        frontRight.setPower(right);
        backRight.setPower(right);
    }

    public void stop() {
        tank(0, 0);
    }

    private void configure(DcMotor motor) {
        motor.setDirection(DcMotor.Direction.FORWARD);
        motor.setZeroPowerBehavior(DcMotor.ZeroPowerBehavior.BRAKE);
        motor.setMode(DcMotor.RunMode.RUN_WITHOUT_ENCODER);
    }

    private double clean(double power) {
        return Math.abs(power) < 0.05 ? 0.0 : Range.clip(power, -1.0, 1.0);
    }
}
