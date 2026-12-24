#ifndef __RACER_VEHICLE_H__
#define __RACER_VEHICLE_H__

// Rear-wheel-drive car dynamics (header-only, no raylib).
//
// The chassis is a planar rigid body (x, y, yaw). The third dimension enters through load
// transfer: the filtered body accelerations and the centre-of-gravity height move load
// between the axles (braking/accelerating) and the sides (cornering), which changes each
// tire's grip. Pitch and roll are only computed for drawing.
//
// Drivetrain: engine torque curve -> automatic gearbox (with a launch clutch and shift
// gaps) -> limited-slip differential -> rear wheels. Every wheel has its own spin state, so
// wheelspin under power and lock-up under braking come out of the tire model. Wheel spin
// is integrated with a linearised implicit step (the tire is very stiff at low speed);
// run the chassis at kPhysicsDt (240 Hz).

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>
#include "math2.h"
#include "tire.h"

namespace Racer
{
  constexpr double kPhysicsDt = 1.0 / 240.0;

  struct EngineSpec
  {
    // Full-throttle torque (Nm) against rpm, linearly interpolated.
    std::vector<std::pair<double, double>> torqueCurve = {
      {800, 180}, {1500, 215}, {2500, 255}, {3500, 285}, {4500, 300},
      {5500, 295}, {6500, 270}, {7200, 240}, {8000, 200}};
    double idleRpm = 900;
    double redlineRpm = 7200;     // fuel cut above this
    double launchRpm = 3500;      // clutch-slip rpm at full throttle when pulling away
    double inertia = 0.15;        // kg m^2 (flywheel + crank)
    double brakeBase = 8.0;       // engine braking: brakeBase + brakePerRpm * rpm (Nm) off-throttle
    double brakePerRpm = 0.006;
  };

  struct CarSpec
  {
    double mass = 1300;           // kg
    double wheelbase = 2.6;       // m
    double cgToFront = 1.25;      // m, centre of gravity behind the front axle (52% front)
    double cgHeight = 0.50;       // m
    double trackFront = 1.55, trackRear = 1.55;
    double yawInertiaScale = 1.0; // Iz = scale * mass * a * b
    double frontRollShare = 0.56; // share of lateral load transfer taken by the front axle (drift-balanced)
    double transferLag = 0.08;    // s, suspension lag of the load transfer (low-pass)

    double overhangFront = 0.85;  // body beyond the front axle (m)
    double overhangRear = 0.75;   // body behind the rear axle (m)
    double bodyWidth = 1.80;

    double wheelRadius = 0.32;
    double wheelInertia = 1.2;    // kg m^2 per wheel (wheel, tire, brake disc, half shaft)
    double maxSteer = 0.72;       // rad of road-wheel angle at full lock (~41 deg, drift angle lock)
    double steerRate = 2.6;       // rad/s of road-wheel angle (fast rack for counter-steering)
    double steeringRatio = 15.0;  // steering-wheel angle / road-wheel angle (display only)

    double dragArea = 0.64;       // Cd * A (m^2)
    double airDensity = 1.225;
    double rollingResistance = 0.012;

    EngineSpec engine;
    std::vector<double> gears = {3.30, 2.10, 1.52, 1.17, 0.95, 0.78};
    double reverseGear = 3.2;
    double finalDrive = 3.9;
    double drivetrainEfficiency = 0.9;
    double shiftUpRpm = 6800;
    double shiftDownRpm = 3000;
    double shiftTime = 0.15;      // s without drive torque while changing gear

    double maxBrakeTorque = 5000; // Nm, all four wheels together
    double brakeBias = 0.63;      // front share (slightly rear-shifted for trail-braking initiation)
    double lsdCoupling = 100;     // Nm per rad/s of left-right wheel speed difference (drift LSD)
    double lsdMaxTorque = 850;    // Nm, most torque the diff can move across
    // m/s: below the first speed the diff lets the wheels differ as much as the turn asks for
    // and only acts on slip; above the second it resists any difference (drift balance).
    double lsdFreeBelow = 6, lsdFullAbove = 12;

    // Drift-balanced sports car tires: stable at steady speed (mild understeer on a skidpad),
    // yet easy to kick into controllable power oversteer under throttle or trail braking.
    TireParams tireFront = FrontTire(), tireRear = RearTire();
    static TireParams FrontTire() { TireParams t; t.mu = 1.03; t.slipAnglePeak = 0.14; return t; }
    static TireParams RearTire() { TireParams t; t.mu = 1.08; t.slipAnglePeak = 0.12; return t; }

    double CgToRear() const { return wheelbase - cgToFront; }
    // Collision box in the body frame (relative to the centre of gravity).
    double BodyFront() const { return cgToFront + overhangFront; }
    double BodyRear() const { return CgToRear() + overhangRear; }
    double FrontWeightShare() const { return CgToRear() / wheelbase; }
  };

  // Driver inputs. steer: -1 (full right) .. 1 (full left) target of the steering wheel;
  // throttle and brake: 0..1 pedal positions.
  struct Controls
  {
    double steer = 0, throttle = 0, brake = 0;
  };

  enum WheelId { FL = 0, FR = 1, RL = 2, RR = 3 };

  // Ground under one wheel: friction scale and rolling-resistance scale.
  struct WheelSurface
  {
    double mu = 1.0, rolling = 1.0;
  };

  struct Wheel
  {
    Vec2 pos;              // body frame, relative to the centre of gravity
    double omega = 0;      // rad/s, positive rolling forwards
    double steer = 0;      // road-wheel angle (rad), with Ackermann
    double load = 0;       // Fz (N)
    double driveTorque = 0, brakeTorque = 0;
    double spin = 0;       // accumulated rotation angle (rad), for drawing
    TireOutput tire;
  };

  class Vehicle
  {
  public:
    CarSpec spec;
    bool absAssist = false, tcsAssist = false;   // driver aids for players
    bool allowReverse = true;                    // hold brake at a standstill to reverse
    WheelSurface surface[4];                     // set per wheel by the world (grass, curbs)

    explicit Vehicle(const CarSpec &s = CarSpec()) : spec(s) { Reset(Vec2(0, 0), 0); }

    void Reset(Vec2 position, double heading)
    {
      m_pos = position;
      m_yaw = heading;
      m_vel = Vec2(0, 0);
      m_yawRate = 0;
      m_steer = 0;
      m_gear = 1;
      m_shiftTimer = 0;
      m_reverseTimer = 0;
      m_axF = m_ayF = 0;
      m_rpm = spec.engine.idleRpm;
      m_tcsCut = 1.0;
      m_applied = Controls();
      m_clutchEngaged = false;
      for (Wheel &w : m_wheels) w = Wheel();
      UpdateGeometry();
      ComputeLoads();
    }

    // Recompute wheel positions after changing spec (e.g. moving the centre of gravity).
    void UpdateGeometry()
    {
      double a = spec.cgToFront, b = spec.CgToRear();
      m_wheels[FL].pos = Vec2(a, spec.trackFront / 2);
      m_wheels[FR].pos = Vec2(a, -spec.trackFront / 2);
      m_wheels[RL].pos = Vec2(-b, spec.trackRear / 2);
      m_wheels[RR].pos = Vec2(-b, -spec.trackRear / 2);
    }

    // Advance by `dt` seconds in fixed kPhysicsDt sub-steps (any remainder is carried over).
    void Update(double dt, const Controls &c)
    {
      m_accum += dt;
      while (m_accum >= kPhysicsDt) {
        Step(kPhysicsDt, c);
        m_accum -= kPhysicsDt;
      }
    }

    void Step(double dt, const Controls &input)
    {
      const CarSpec &s = spec;
      Controls c = input;
      c.steer = Clamp(c.steer, -1, 1);
      c.throttle = Clamp(c.throttle, 0, 1);
      c.brake = Clamp(c.brake, 0, 1);

      Vec2 vb = Rotate(m_vel, -m_yaw);   // body-frame velocity

      // ---- gearbox: automatic, reverse by holding the brake at a standstill ----
      UpdateReverse(dt, c, vb.x);
      double throttle = c.throttle, brake = c.brake;
      if (m_gear < 0) std::swap(throttle, brake);   // in reverse the pedals swap roles
      if (m_shiftTimer > 0) m_shiftTimer = std::max(0.0, m_shiftTimer - dt);
      AutoShift();

      // ---- steering rack (rate limited) with Ackermann geometry ----
      m_steer = Approach(m_steer, c.steer * s.maxSteer, s.steerRate * dt);
      ApplyAckermann();

      // ---- tire loads from the (lagged) accelerations ----
      ComputeLoads();

      // ---- engine and clutch ----
      double ratio = GearRatio();
      double rearOmega = 0.5 * (m_wheels[RL].omega + m_wheels[RR].omega);
      double wheelRpm = rearOmega * ratio * 60.0 / (2 * kPi);   // engine rpm if the clutch is closed
      const EngineSpec &e = s.engine;
      double engineTorque = 0;
      m_clutchEngaged = false;
      if (m_shiftTimer > 0) {
        m_rpm = std::max(e.idleRpm, wheelRpm);
      }
      else if (wheelRpm < e.idleRpm + 300) {
        // pulling away: the clutch slips and passes the engine torque at a launch rpm
        m_rpm = std::max(wheelRpm, e.idleRpm + throttle * (e.launchRpm - e.idleRpm));
        engineTorque = throttle * EngineTorque(m_rpm);
      }
      else {
        m_clutchEngaged = true;
        m_rpm = wheelRpm;
        double brakeT = (e.brakeBase + e.brakePerRpm * m_rpm) * (1.0 - throttle);
        engineTorque = (m_rpm > e.redlineRpm) ? -brakeT : throttle * EngineTorque(m_rpm) - brakeT;
      }
      if (tcsAssist) {
        double rearSlip = std::max(m_wheels[RL].tire.slipRatio, m_wheels[RR].tire.slipRatio);
        double target = rearSlip > 1.3 * s.tireRear.slipRatioPeak ? 0.2 : 1.0;
        m_tcsCut = Approach(m_tcsCut, target, (target < m_tcsCut ? 12.0 : 3.0) * dt);
        if (engineTorque > 0) engineTorque *= m_tcsCut;
      }
      double axleTorque = engineTorque * ratio * s.drivetrainEfficiency;
      m_applied = Controls{c.steer, throttle, brake};

      // ---- wheels: drive torque + tire reaction, implicit in omega ----
      double rearInertia = s.wheelInertia;
      if (m_clutchEngaged) rearInertia += e.inertia * ratio * ratio / 2;   // engine spins with the wheels

      double resist[4];   // inertia plus the tire's pull over one step: what a torque has to turn
      for (int i = 0; i < 4; i++) {
        Wheel &w = m_wheels[i];
        bool rear = i >= RL;
        const TireParams &tp = rear ? s.tireRear : s.tireFront;
        double inertia = rear ? rearInertia : s.wheelInertia;
        w.driveTorque = rear ? axleTorque / 2 : 0;
        Vec2 v = ContactVelocity(w, vb);

        double mu = surface[i].mu;
        TireOutput t0 = ComputeTire(tp, w.load, v.x, v.y, w.omega * s.wheelRadius, mu);
        const double h = 0.01;
        TireOutput t1 = ComputeTire(tp, w.load, v.x, v.y, (w.omega + h) * s.wheelRadius, mu);
        double k = std::max(0.0, (t1.fx - t0.fx) / h);   // dFx / d omega
        double r = s.wheelRadius;
        resist[i] = inertia + dt * r * k;
        w.omega += dt * (w.driveTorque - r * t0.fx) / inertia / (1.0 + dt * r * k / inertia);

        // the brake can stop the wheel but not reverse it
        double bt = brake * s.maxBrakeTorque * (rear ? (1 - s.brakeBias) : s.brakeBias) / 2;
        if (absAssist && w.tire.slipRatio < -1.3 * tp.slipRatioPeak) bt *= 0.3;
        w.brakeTorque = bt;
        double dw = bt * dt / inertia;
        if (std::fabs(w.omega) <= dw) w.omega = 0;
        else w.omega -= Sign(w.omega) * dw;
      }

      // limited-slip differential: viscous coupling, solved implicitly, torque capped.
      // Against the wheels' inertia alone it would act ~10 times too strong at walking pace,
      // where the tires hold the wheels, and lock the axle when pulling away on full lock.
      {
        Wheel &l = m_wheels[RL], &rr = m_wheels[RR];
        // On full lock the wheels need very different speeds. Resisting that drags the inner one
        // into a slip, for which traction control then cuts the power: stuck at 15 km/h.
        double turn = -m_yawRate * s.trackRear / s.wheelRadius;   // left - right when both roll freely
        double free = 1 - Clamp((vb.Length() - s.lsdFreeBelow) / (s.lsdFullAbove - s.lsdFreeBelow), 0, 1);
        double give = dt * (1 / resist[RL] + 1 / resist[RR]);   // speed difference lost per Nm
        double t = s.lsdCoupling * (l.omega - rr.omega - free * turn) / (1.0 + s.lsdCoupling * give);
        t = Clamp(t, -s.lsdMaxTorque, s.lsdMaxTorque);
        l.omega -= t * dt / resist[RL];
        rr.omega += t * dt / resist[RR];
      }

      // ---- tire forces at the updated wheel speeds -> chassis ----
      Vec2 force(0, 0);
      double torque = 0;
      for (int i = 0; i < 4; i++) {
        Wheel &w = m_wheels[i];
        const TireParams &tp = i >= RL ? s.tireRear : s.tireFront;
        Vec2 v = ContactVelocity(w, vb);
        w.tire = ComputeTire(tp, w.load, v.x, v.y, w.omega * s.wheelRadius, surface[i].mu);
        // rolling resistance: a force at the contact patch against the rolling direction
        // (faded in over 0.5 m/s so the car can rest and pull away)
        double roll = s.rollingResistance * surface[i].rolling * w.load * Clamp(v.x / 0.5, -1, 1);
        Vec2 f = Rotate(Vec2(w.tire.fx - roll, w.tire.fy), w.steer);
        force += f;
        torque += Cross(w.pos, f);
        w.spin = std::fmod(w.spin + w.omega * dt, 2 * kPi);
      }
      double speed = vb.Length();
      force -= vb * (0.5 * s.airDensity * s.dragArea * speed);

      Vec2 accBody = force * (1.0 / s.mass);
      m_vel += Rotate(accBody, m_yaw) * dt;
      m_yawRate += torque / YawInertia() * dt;
      m_yaw += m_yawRate * dt;
      m_pos += m_vel * dt;

      double blend = dt / (s.transferLag + dt);
      m_axF += (accBody.x - m_axF) * blend;
      m_ayF += (accBody.y - m_ayF) * blend;
      m_time += dt;
    }

    // ---- state access ----
    Vec2 Position() const { return m_pos; }
    double Yaw() const { return m_yaw; }
    Vec2 Velocity() const { return m_vel; }
    Vec2 BodyVelocity() const { return Rotate(m_vel, -m_yaw); }
    double YawRate() const { return m_yawRate; }
    double Speed() const { return m_vel.Length(); }
    double ForwardSpeed() const { return BodyVelocity().x; }
    // Angle between the heading and the direction of travel (rad); large while drifting.
    double BodySlip() const
    {
      Vec2 v = BodyVelocity();
      return v.Length() < 0.5 ? 0.0 : std::atan2(v.y, std::fabs(v.x));
    }
    Vec2 Acceleration() const { return Vec2(m_axF, m_ayF); }   // body frame, filtered (m/s^2)
    double SteerAngle() const { return m_steer; }               // road-wheel angle (rad)
    double SteeringWheelDegrees() const { return m_steer * spec.steeringRatio * 180.0 / kPi; }
    double Rpm() const { return m_rpm; }
    int Gear() const { return m_gear; }                         // -1 reverse, 1..n
    bool Shifting() const { return m_shiftTimer > 0; }
    bool ClutchClosed() const { return m_clutchEngaged; }        // false: changing gear or pulling away
    double TcsCut() const { return tcsAssist ? m_tcsCut : 1; }  // share of the engine torque it lets through
    const Controls &Applied() const { return m_applied; }       // pedals after reverse swap
    const Wheel &GetWheel(int i) const { return m_wheels[i]; }
    double YawInertia() const { return spec.yawInertiaScale * spec.mass * spec.cgToFront * spec.CgToRear(); }
    double Time() const { return m_time; }
    // Visual body attitude (rad): nose dives under braking, leans out in corners.
    double BodyPitch() const { return -m_axF / kGravity * 0.035; }
    double BodyRoll() const { return m_ayF / kGravity * 0.06; }

    void SetPose(Vec2 position, double heading) { m_pos = position; m_yaw = heading; }

    // ---- collision interface ----
    double InvMass() const { return 1.0 / spec.mass; }
    double InvInertia() const { return 1.0 / YawInertia(); }
    Vec2 ToWorld(Vec2 local) const { return m_pos + Rotate(local, m_yaw); }
    Vec2 WheelWorld(int i) const { return ToWorld(m_wheels[i].pos); }
    // Velocity of a world point fixed to the chassis.
    Vec2 PointVelocity(Vec2 world) const { return m_vel + Cross(m_yawRate, world - m_pos); }
    void ApplyImpulse(Vec2 world, Vec2 impulse)
    {
      m_vel += impulse * InvMass();
      m_yawRate += Cross(world - m_pos, impulse) * InvInertia();
    }
    void Translate(Vec2 d) { m_pos += d; }
    // Corners of the collision box in world space: front-left, front-right, rear-right, rear-left.
    void Corners(Vec2 out[4]) const
    {
      double f = spec.BodyFront(), r = spec.BodyRear(), w = spec.bodyWidth / 2;
      out[0] = ToWorld(Vec2(f, w));
      out[1] = ToWorld(Vec2(f, -w));
      out[2] = ToWorld(Vec2(-r, -w));
      out[3] = ToWorld(Vec2(-r, w));
    }
    void SetVelocity(Vec2 worldVel, double yawRate)
    {
      m_vel = worldVel;
      m_yawRate = yawRate;
      Vec2 vb = Rotate(m_vel, -m_yaw);
      for (Wheel &w : m_wheels) w.omega = ContactVelocity(w, vb).x / spec.wheelRadius;
    }

    // Put the gearbox in the gear the automatic would hold at the current wheel speed
    // (after SetVelocity, so a car placed at speed doesn't start over-revving in first).
    void SelectGear()
    {
      double rearOmega = 0.5 * (m_wheels[RL].omega + m_wheels[RR].omega);
      double toRpm = rearOmega * spec.finalDrive * 60.0 / (2 * kPi);
      int n = (int)spec.gears.size();
      m_gear = 1;
      while (m_gear < n && toRpm * spec.gears[m_gear - 1] > spec.shiftUpRpm - 700) m_gear++;
      m_shiftTimer = 0;
      m_rpm = std::max(spec.engine.idleRpm, toRpm * spec.gears[m_gear - 1]);
    }

    double EngineTorque(double rpm) const
    {
      const auto &c = spec.engine.torqueCurve;
      if (rpm <= c.front().first) return c.front().second;
      for (size_t i = 1; i < c.size(); i++) {
        if (rpm <= c[i].first) {
          double t = (rpm - c[i - 1].first) / (c[i].first - c[i - 1].first);
          return c[i - 1].second + t * (c[i].second - c[i - 1].second);
        }
      }
      return c.back().second;
    }

    double GearRatio() const
    {
      if (m_gear < 0) return -spec.reverseGear * spec.finalDrive;
      return spec.gears[m_gear - 1] * spec.finalDrive;
    }

  private:
    Vec2 m_pos, m_vel;
    double m_yaw = 0, m_yawRate = 0, m_steer = 0;
    int m_gear = 1;
    double m_shiftTimer = 0, m_reverseTimer = 0;
    double m_axF = 0, m_ayF = 0;
    double m_rpm = 0, m_tcsCut = 1, m_accum = 0, m_time = 0;
    bool m_clutchEngaged = false;
    Controls m_applied;
    Wheel m_wheels[4];

    // Contact-patch velocity of a wheel in its own (steered) frame.
    Vec2 ContactVelocity(const Wheel &w, const Vec2 &vb) const
    {
      Vec2 v = vb + Cross(m_yawRate, w.pos);
      return Rotate(v, -w.steer);
    }

    void ApplyAckermann()
    {
      double d = m_steer;
      if (std::fabs(d) < 1e-5) {
        m_wheels[FL].steer = m_wheels[FR].steer = d;
      }
      else {
        double L = spec.wheelbase, t = spec.trackFront;
        double R = L / std::tan(std::fabs(d));   // turn radius at the rear-axle centre
        double inner = std::atan(L / (R - t / 2)), outer = std::atan(L / (R + t / 2));
        if (d > 0) { m_wheels[FL].steer = inner; m_wheels[FR].steer = outer; }   // turning left
        else { m_wheels[FR].steer = -inner; m_wheels[FL].steer = -outer; }
      }
      m_wheels[RL].steer = m_wheels[RR].steer = 0;
    }

    void ComputeLoads()
    {
      const CarSpec &s = spec;
      double a = s.cgToFront, b = s.CgToRear(), L = s.wheelbase;
      double weight = s.mass * kGravity;
      double longTransfer = s.mass * m_axF * s.cgHeight / L;   // moves load to the rear when accelerating
      double front = weight * b / L - longTransfer;
      double rear = weight * a / L + longTransfer;
      front = Clamp(front, 0, weight);
      rear = weight - front;
      double lat = s.mass * m_ayF * s.cgHeight;                // ay > 0 (turning left) loads the right side
      SplitAxle(front, s.frontRollShare * lat / s.trackFront, m_wheels[FL], m_wheels[FR]);
      SplitAxle(rear, (1 - s.frontRollShare) * lat / s.trackRear, m_wheels[RL], m_wheels[RR]);
    }

    static void SplitAxle(double axle, double transfer, Wheel &left, Wheel &right)
    {
      double l = axle / 2 - transfer;
      l = Clamp(l, 0, axle);   // a lifted wheel carries nothing
      left.load = l;
      right.load = axle - l;
    }

    void AutoShift()
    {
      if (m_gear < 1 || m_shiftTimer > 0) return;
      double rearOmega = 0.5 * (m_wheels[RL].omega + m_wheels[RR].omega);
      double toRpm = rearOmega * spec.finalDrive * 60.0 / (2 * kPi);
      double rpm = toRpm * spec.gears[m_gear - 1];
      int n = (int)spec.gears.size();
      if (rpm > spec.shiftUpRpm && m_gear < n) {
        m_gear++;
        m_shiftTimer = spec.shiftTime;
      }
      else if (m_gear > 1 && rpm < spec.shiftDownRpm &&
               toRpm * spec.gears[m_gear - 2] < spec.shiftUpRpm - 700) {
        m_gear--;
        m_shiftTimer = spec.shiftTime;
      }
    }

    void UpdateReverse(double dt, const Controls &c, double forwardSpeed)
    {
      bool slow = std::fabs(forwardSpeed) < 0.5;
      bool wantReverse = allowReverse && m_gear >= 1 && slow && c.brake > 0.5 && c.throttle < 0.05;
      bool wantForward = m_gear < 0 && slow && c.throttle > 0.5 && c.brake < 0.05;
      if (m_gear < 0 && !allowReverse) wantForward = true;
      if (wantReverse || wantForward) {
        m_reverseTimer += dt;
        if (m_reverseTimer > 0.4 || (m_gear < 0 && !allowReverse)) {
          m_gear = wantReverse ? -1 : 1;
          m_reverseTimer = 0;
        }
      }
      else {
        m_reverseTimer = 0;
      }
    }
  };
}

#endif
