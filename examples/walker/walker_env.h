#ifndef __WALKER_ENV_H__
#define __WALKER_ENV_H__

// 2D legged locomotion environment.
//   legs = 1: hopper   - torso + one leg (thigh, shin, foot)
//   legs = 2: humanoid - head, torso, two arms (upper arm, forearm) and two legs
// Hips, knees, ankles, shoulders and elbows are motorised; the neck is a passive,
// slightly springy joint. The task is to move in +x as far as possible without falling.
//
// The ground is flat by default. With stairHeight > 0 and/or slopeDegrees > 0 each
// episode gets random flights of stairs (rises up to stairHeight) and ramps (up to
// slopeDegrees), up and down. The humanoid also observes the ground height ahead of it,
// so a policy trained on flat ground can be fine-tuned on rough terrain without
// changing the network's input size.

#include <cmath>
#include <random>
#include <vector>
#include <Eigen/Dense>
#include "physics.h"

class WalkerEnv
{
public:
  struct Segment { double length, radius, mass; };
  struct Motor { double lower, upper, maxTorque, damping; };

  // Body dimensions (m, kg). The hopper keeps its original proportions so saved
  // hopper models stay valid; the humanoid is roughly human-shaped (~1.6 m, 40 kg).
  struct Spec
  {
    Segment torso, thigh, shin, foot, head, upperArm, forearm;
    Motor hip, knee, ankle, shoulder, elbow;
  };

  static Spec HopperSpec()
  {
    return {
      {0.5, 0.06, 10}, {0.45, 0.05, 4}, {0.45, 0.04, 3}, {0.25, 0.04, 1}, {}, {}, {},
      {-0.6, 1.4, 100, 1.0}, {-2.0, 0.0, 80, 1.0}, {-0.6, 0.6, 30, 0.5}, {}, {}
    };
  }

  static Spec HumanoidSpec()
  {
    return {
      {0.55, 0.09, 14}, {0.42, 0.06, 5}, {0.42, 0.05, 3}, {0.24, 0.04, 1},
      {0.08, 0.10, 3}, {0.28, 0.04, 1.5}, {0.26, 0.035, 1},
      {-0.6, 1.5, 120, 1.0}, {-2.2, 0.0, 100, 1.0}, {-0.6, 0.6, 40, 0.5},
      {-1.0, 2.5, 30, 0.5}, {0.0, 2.4, 20, 0.3}
    };
  }

  static constexpr double footAnkle = 0.3;    // ankle position along the foot, from the heel
  static constexpr double controlDt = 0.02;   // 50 Hz control
  static constexpr int substeps = 5;          // 250 Hz physics
  static constexpr int maxSteps = 1000;       // 20 s episodes
  static constexpr double fallHeight = 0.75;  // torso centre below this => fallen
  static constexpr double fallAngle = 1.0;    // |torso angle| above this => fallen

  // Which side of the figure a body is on, for drawing.
  enum Side { CENTER, NEAR, FAR };

  // Ground-height samples observed by the humanoid, relative to the torso's x.
  static constexpr int terrainSamples = 10;
  static constexpr double terrainOffsets[terrainSamples] = {-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5};

  Physics::World world;
  int legs;
  int steps = 0;
  double stairHeight = 0.0;   // max rise of generated stairs; 0 = no stairs
  double slopeDegrees = 0.0;  // max angle of generated ramps; 0 = no ramps
  // > 0: difficulty ramp. The first rampStart metres are flat, then stair rises and ramp
  // angles grow linearly until they reach their maximum rampLength metres later, so each
  // map is a small curriculum: harder ground is only met by a policy that gets that far.
  double rampLength = 0.0;
  // > 0: reward a human-like gait (humanoid only), up to gaitWeight per step. A gait clock
  // (period gaitPeriod, phase observed as sin/cos) drives a reference: hip l follows
  // gaitHipAmplitude * sin(phase + l*pi), i.e. the legs alternate, and each shoulder swings
  // opposite to its own-side leg (shoulder ~ -armSwingGain * hip reference). The reward is
  // split evenly between legs and arms tracking it (LegMatch() / ArmMatch()).
  // Without it the policy is free to hop on one leg with the other trailing and the arms
  // pinned back as counterweights. Matching only relations (hip0 ~ -hip1, shoulder ~ -hip)
  // is not enough: standing with every joint at 0 satisfies them, so the policy shuffles
  // with no swing at all; a reference with a fixed amplitude and rhythm rules that out.
  // Changes the observation size (adds the clock), so gait models need --gait to load.
  double gaitWeight = 0.0;
  static constexpr double armSwingGain = 1.0;
  static constexpr double gaitPeriod = 0.85;         // s per stride (both legs)
  static constexpr double gaitHipAmplitude = 0.35;   // rad
  static constexpr double gaitScale = 0.25;          // mean squared error (rad^2) at which a match is exp(-1)
  static constexpr double targetSpeed = 1.3;         // m/s target walking speed when --gait > 0
  static constexpr double rampStart = 5.0;
  std::vector<Side> side;   // per body
  int head = -1;            // humanoid only

  WalkerEnv(int legs, unsigned seed, double stairHeight = 0.0, double slopeDegrees = 0.0,
            double rampLength = 0.0)
    : legs(legs), stairHeight(stairHeight), slopeDegrees(slopeDegrees), rampLength(rampLength),
      m_spec(legs == 1 ? HopperSpec() : HumanoidSpec()), m_rng(seed) { Reset(); }

  bool Humanoid() const { return legs == 2; }
  int ActionSize() const { return 3 * legs + (Humanoid() ? 4 : 0); }
  bool GaitClock() const { return Humanoid() && gaitWeight > 0; }
  int ObservationSize() const
  {
    return 5 + 2 * ActionSize() + legs + (Humanoid() ? terrainSamples : 0) + (GaitClock() ? 2 : 0);
  }
  double GaitPhase() const { return m_phaseOffset + 2 * M_PI * steps * controlDt / gaitPeriod; }
  double HipReference(int l) const { return gaitHipAmplitude * std::sin(GaitPhase() + l * M_PI); }

  void Reset()
  {
    std::uniform_real_distribution<double> noise(-0.05, 0.05);
    world = Physics::World();
    m_joints.clear();
    m_feet.clear();
    side.clear();
    const Spec &s = m_spec;

    // Build the figure in a slightly perturbed standing pose; legs spread for the humanoid.
    double torsoAngle = noise(m_rng);
    m_torso = AddBody(torsoAngle, s.torso, CENTER);
    double initSign = Humanoid() ? (m_flipStart ? -1.0 : 1.0) : 1.0;
    if (Humanoid()) m_flipStart = !m_flipStart;
    for (int l = 0; l < legs; l++) {
      Side sd = l == 0 ? NEAR : FAR;
      double hip = (legs == 2 ? (l == 0 ? initSign * 0.15 : -initSign * 0.15) : 0.0) + noise(m_rng);
      double knee = -0.05 + noise(m_rng);
      double thighAngle = torsoAngle + hip;
      double shinAngle = thighAngle + knee;

      int thigh = AddBody(thighAngle, s.thigh, sd);
      int shin = AddBody(shinAngle, s.shin, sd);
      int foot = AddBody(M_PI / 2, s.foot, sd);   // flat on the ground, toes forward
      m_joints.push_back(AddJoint(m_torso, thigh, 0.0, s.hip));
      m_joints.push_back(AddJoint(thigh, shin, 0.0, s.knee));
      int ankle = AddJoint(shin, foot, M_PI / 2, s.ankle);
      world.joints[ankle].localB = {0, s.foot.length / 2 - footAnkle * s.foot.length};   // heel behind the ankle
      m_joints.push_back(ankle);
      m_feet.push_back(foot);
    }

    if (Humanoid()) {
      Physics::Vec2 shoulderOnTorso = {0, s.torso.length / 2 - 0.04};
      for (int l = 0; l < 2; l++) {
        Side sd = l == 0 ? NEAR : FAR;
        double shoulder = (l == 0 ? -initSign * 0.1 : initSign * 0.1) + noise(m_rng);   // opposite to the legs
        double elbow = 0.2 + noise(m_rng);
        int upper = AddBody(torsoAngle + shoulder, s.upperArm, sd);
        int fore = AddBody(torsoAngle + shoulder + elbow, s.forearm, sd);
        int sj = AddJoint(m_torso, upper, 0.0, s.shoulder);
        world.joints[sj].localA = shoulderOnTorso;
        m_joints.push_back(sj);
        m_joints.push_back(AddJoint(upper, fore, 0.0, s.elbow));
      }

      // Head points up (angle pi) from the top of the torso on a passive neck.
      head = AddBody(torsoAngle + M_PI, s.head, CENTER);
      int neck = world.AddJoint(m_torso, head, M_PI, -0.2, 0.2, 0.0, 3.0);
      world.joints[neck].localA = {0, s.torso.length / 2};
      m_phaseOffset = (initSign > 0 ? 0.0 : M_PI) + std::uniform_real_distribution<double>(-0.2, 0.2)(m_rng);
    }
    PlaceChain();
    GenerateTerrain();

    // Drop the figure so its lowest point just touches the ground (flat at the start).
    double lowest = 1e9;
    for (const Physics::Body &b : world.bodies) {
      lowest = std::min(lowest, std::min(b.Top().y, b.Bottom().y) - b.radius);
    }
    for (Physics::Body &b : world.bodies) b.pos.y -= lowest;

    m_lastX = TorsoX();
    m_prevAction = Eigen::RowVectorXd::Zero(ActionSize());
    steps = 0;
  }

  const Physics::Body &Torso() const { return world.bodies[m_torso]; }
  double TorsoX() const { return Torso().pos.x; }
  // Torso height above the ground directly below it.
  double TorsoClearance() const { return Torso().pos.y - world.terrain.Height(Torso().pos.x); }

  Eigen::RowVectorXd Observe() const
  {
    const Physics::Body &t = Torso();
    Eigen::RowVectorXd s(ObservationSize());
    int k = 0;
    s(k++) = (TorsoClearance() - 1.2) / 0.3;
    s(k++) = t.angle;
    s(k++) = t.vel.x / 2.0;
    s(k++) = t.vel.y / 2.0;
    s(k++) = t.angVel / 5.0;
    for (int j : m_joints) {
      s(k++) = world.JointAngle(j);
      s(k++) = world.JointSpeed(j) / 10.0;
    }
    for (int f : m_feet) {
      s(k++) = world.OnGround(f) ? 1.0 : 0.0;
    }
    if (Humanoid()) {
      double base = world.terrain.Height(t.pos.x);
      for (double dx : terrainOffsets) {
        s(k++) = (world.terrain.Height(t.pos.x + dx) - base) / 0.3;
      }
    }
    if (GaitClock()) {
      s(k++) = std::sin(GaitPhase());
      s(k++) = std::cos(GaitPhase());
    }
    return s;
  }

  struct StepResult
  {
    double reward;
    bool terminal;    // fell over
    bool truncated;   // time limit
  };

  // action: ActionSize() motor commands in [-1, 1]: hip, knee, ankle per leg, then
  // shoulder, elbow per arm (humanoid).
  StepResult Step(const Eigen::RowVectorXd &action)
  {
    for (int i = 0; i < substeps; i++) {
      for (size_t j = 0; j < m_joints.size(); j++) world.Motor(m_joints[j], action(j));
      world.Step(controlDt / substeps);
    }
    steps++;

    double x = TorsoX();
    double speed = (x - m_lastX) / controlDt;
    m_lastX = x;

    StepResult r;
    r.terminal = Fallen();
    if (Humanoid()) {
      double uprightPenalty = 0.15 * Torso().angle * Torso().angle;
      double smoothPenalty = 0.01 * (action - m_prevAction).squaredNorm();
      if (gaitWeight > 0) {
        double speedErr = speed - targetSpeed;
        double forwardReward = 2.0 * std::exp(-1.5 * speedErr * speedErr) + (speed < 0 ? speed : 0.0);
        double flightPenalty = (!FootOnGround(0) && !FootOnGround(1)) ? 0.35 : 0.0;
        double bouncePenalty = 0.10 * Torso().vel.y * Torso().vel.y;
        double crouch = std::max(0.0, 1.10 - TorsoClearance());
        double crouchPenalty = 20.0 * crouch * crouch;
        double elbowErr = 0.0;
        for (int l = 0; l < 2; l++) {
          double de = ElbowAngle(l) - 0.75;
          elbowErr += de * de / 2.0;
        }
        double elbowPenalty = 1.5 * elbowErr;
        double speedGate = std::clamp(speed / 0.6, 0.0, 1.0);
        r.reward = forwardReward + 1.0 - 1e-3 * action.squaredNorm() - uprightPenalty - smoothPenalty -
                   flightPenalty - bouncePenalty - crouchPenalty - elbowPenalty +
                   gaitWeight * speedGate * (0.5 * LegMatch() + 0.5 * ArmMatch());
      }
      else {
        double forwardReward = std::min(speed, 2.0);
        r.reward = forwardReward + 1.0 - 1e-3 * action.squaredNorm() - uprightPenalty - smoothPenalty;
      }
    }
    else {
      r.reward = speed + 1.0 - 1e-3 * action.squaredNorm();   // forward speed + alive bonus - effort
    }
    m_prevAction = action;
    if (r.terminal) r.reward -= 1.0;                          // no alive bonus for the fatal step
    r.truncated = !r.terminal && steps >= maxSteps;
    return r;
  }

  Eigen::RowVectorXd MirrorAction(const Eigen::RowVectorXd &a) const
  {
    if (!Humanoid()) return a;
    Eigen::RowVectorXd m = a;
    m.segment(0, 3).swap(m.segment(3, 3));
    m.segment(6, 2).swap(m.segment(8, 2));
    return m;
  }

  Eigen::RowVectorXd MirrorObservation(const Eigen::RowVectorXd &s) const
  {
    if (!Humanoid()) return s;
    Eigen::RowVectorXd m = s;
    m.segment(5, 6).swap(m.segment(11, 6));
    m.segment(17, 4).swap(m.segment(21, 4));
    std::swap(m(25), m(26));
    if (GaitClock()) {
      m(m.size() - 2) = -m(m.size() - 2);
      m(m.size() - 1) = -m(m.size() - 1);
    }
    return m;
  }

  // Shoulder / elbow / hip angles for arm/leg l (0 near, 1 far). Humanoid only.
  double ShoulderAngle(int l) const { return world.JointAngle(m_joints[6 + 2 * l]); }
  double ElbowAngle(int l) const { return world.JointAngle(m_joints[7 + 2 * l]); }
  double HipAngle(int l) const { return world.JointAngle(m_joints[3 * l]); }
  bool FootOnGround(int l) const { return world.OnGround(m_feet[l]); }
  double FootX(int l) const { return world.bodies[m_feet[l]].pos.x; }

  double ContactMatch() const
  {
    if (!Humanoid()) return 1.0;
    bool c0 = world.OnGround(m_feet[0]), c1 = world.OnGround(m_feet[1]);
    double s = std::sin(GaitPhase());
    if (s > 0.15) return (c0 && !c1) ? 1.0 : (c0 && c1 ? 0.2 : 0.0);
    if (s < -0.15) return (c1 && !c0) ? 1.0 : (c0 && c1 ? 0.2 : 0.0);
    return (c0 || c1) ? 1.0 : 0.0;
  }

  // 1 when both arms swing opposite to their own-side actual hip, falling towards 0 as
  // they deviate. 1 for the hopper.
  double ArmMatch() const
  {
    if (!Humanoid()) return 1.0;
    double shoulderErr = 0;
    for (int l = 0; l < 2; l++) {
      double ds = ShoulderAngle(l) + 0.6 * (HipAngle(l) - HipAngle(1 - l));
      shoulderErr += ds * ds / 2;
    }
    return std::exp(-shoulderErr / gaitScale);
  }

  // 1 when foot contacts and hips follow the gait clock's alternating reference. 1 for the hopper.
  double LegMatch() const
  {
    if (!Humanoid()) return 1.0;
    double err = 0;
    for (int l = 0; l < 2; l++) {
      double d = HipAngle(l) - HipReference(l);
      err += d * d / 2;
    }
    double hipMatch = std::exp(-err / gaitScale);
    return 0.6 * ContactMatch() + 0.4 * hipMatch;
  }

  bool Fallen() const
  {
    const Physics::Body &t = Torso();
    return TorsoClearance() < fallHeight || std::fabs(t.angle) > fallAngle || world.OnGround(m_torso, 0.0) ||
           (head >= 0 && world.OnGround(head, 0.0));
  }

private:
  Spec m_spec;
  std::mt19937 m_rng;
  int m_torso = 0;
  std::vector<int> m_joints;   // motorised joints, in action order
  std::vector<int> m_feet;
  double m_lastX = 0;
  double m_phaseOffset = 0.0;
  bool m_flipStart = false;
  Eigen::RowVectorXd m_prevAction;

  int AddBody(double angle, const Segment &seg, Side sd)
  {
    side.push_back(sd);
    return world.AddBody({0, 0}, angle, seg.length, seg.radius, seg.mass);
  }

  int AddJoint(int parent, int child, double refAngle, const Motor &m)
  {
    return world.AddJoint(parent, child, refAngle, m.lower, m.upper, m.maxTorque, m.damping);
  }

  // Flat start area, then a random sequence of stair flights and ramps, each going up
  // or down, separated by flat landings. Heights never go below 0.
public:
  // Fraction of the maximum stair rise / ramp angle used for features starting at x:
  // 1 everywhere without a ramp; with one, a small floor right after the flat lead-in
  // (so features are visible but easy), growing linearly to 1.
  double Difficulty(double x) const
  {
    if (rampLength <= 0) return 1.0;
    return std::clamp((x - rampStart) / rampLength, 0.1, 1.0);
  }

private:
  void GenerateTerrain()
  {
    Physics::Terrain &tr = world.terrain;
    tr.Clear();
    bool stairs = stairHeight > 0, ramps = slopeDegrees > 0;
    if (!stairs && !ramps) return;
    std::uniform_real_distribution<double> u(0, 1);
    // Without a difficulty ramp the first feature starts 1.5 - 3 m ahead; with one, after
    // the flat lead-in.
    double x = rampLength > 0 ? rampStart : 1.5 + 1.5 * u(m_rng);
    double h = 0;
    tr.AddPoint(-1e3, 0.0);
    tr.AddPoint(x, 0.0);
    while (x < 60) {
      double level = Difficulty(x);
      bool up = h <= 0 || u(m_rng) < 0.5;
      bool useStairs = stairs && (!ramps || u(m_rng) < 0.5);
      if (useStairs) {
        int n = 3 + (int)(u(m_rng) * 5);                         // 3 - 7 steps per flight
        double rise = level * stairHeight * (0.5 + 0.5 * u(m_rng));
        double tread = 0.3 + 0.15 * u(m_rng);
        for (int i = 0; i < n; i++) {
          h = up ? h + rise : std::max(0.0, h - rise);
          tr.AddStep(x, h);
          x += tread;
        }
        tr.AddPoint(x, h);
      }
      else {
        double angle = std::max(0.5, level * slopeDegrees * (0.4 + 0.6 * u(m_rng))) * M_PI / 180;
        double length = 2.0 + 3.0 * u(m_rng);                   // horizontal run, 2 - 5 m
        double dh = up ? length * std::tan(angle) : -std::min(length * std::tan(angle), h);
        x += std::fabs(dh) / std::tan(angle);
        h += dh;
        tr.AddPoint(x, h);
      }
      x += 1.0 + 2.0 * u(m_rng);                               // landing
      tr.AddPoint(x, h);
    }
  }

  // Positions every body from the torso outwards so that all joints start closed
  // (joints are added parent-first).
  void PlaceChain()
  {
    Physics::Body &torso = world.bodies[m_torso];
    torso.pos = {0, 2.0};
    for (const Physics::Joint &j : world.joints) {
      const Physics::Body &a = world.bodies[j.a];
      Physics::Body &b = world.bodies[j.b];
      Physics::Vec2 anchor = a.WorldPoint(j.localA);
      b.pos = anchor - Physics::Rotate(j.localB, b.angle);
    }
  }
};

#endif
