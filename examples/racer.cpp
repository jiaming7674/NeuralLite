#include <raylib.h>
#include <rlgl.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <deque>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include "racer/vehicle.h"
#include "racer/input.h"
#include "racer/gamepad.h"
#include "racer/rumble.h"
#include "racer/audio.h"
#include "racer/speaker.h"
#include "racer/track.h"
#include "racer/collision.h"
#include "racer/world.h"
#include "racer/bot.h"
#include "racer/render3d.h"
#include "racer/effects.h"
#include "racer/camera.h"
#include "racer/graphics.h"
#include "racer/layout.h"
#include "racer/tags.h"
#include "racer/sensors.h"
#include "racer/hud.h"
#include "racer/race_env.h"
#include "racer/trainer.h"

using namespace Racer;

// 3D rear-wheel-drive racing car (phases 1-3: physics, track, 3D scene, cameras, monitor panels).
// Usage:
//   run                  drive on the standard circuit against scripted bots
//   run --track N        random circuit N instead (same N, same track)
//   run --track oval     1200 m straights and 80 m corners (oval-cw: clockwise)
//   run --bots N         number of scripted opponents (default 3)
//   run --graphics low|medium|high   picture quality for this run (default: as set in the G menu)
//   run --spectate       no player car: watch the bots (god view)
//   run --ai             the trained model drives the player car (--model P; key I switches)
//   run --check          physics, track, collision and RL-environment checks (exit code = failures)
//   run --train N        train the TD3 driver for N decisions (--stage 1|2, --resume, --seed S,
//                        --hidden H, --noise X, --demo N, --model P); keeps the best checkpoint
//       --from P             start from model P (default: the previous stage's)
//       --critic-warmup N    critic-only decisions first
//       --oval-share X       share of episodes on ovals
//       --hard-starts X      share of starts at tight corners (fast, or stopped with a pedal down)
//       --track-pool N       train on random tracks 1..N (default 40, at most 1000)
//       --fast-corners X     share of episodes that arrive fast at a tight corner
//       --eval-seed S        evaluate on random tracks S.. (also --eval; default 1001)
//       --drift-scale X  --straight-steer X  --straight-yaw X  --time-penalty X
//       --crash-impulse X  --crash-penalty X      reward overrides
//       --hairpin-share X    share of the ovals that have 15..50 m corners
//       --episode-time S  --start-speed V   shorter episodes; random starts up to V m/s
//       --anchor W  --anchor-end W          stay close to the starting actor (td3.h)
//       --actor-lr X  --target-noise X  --eval-tracks N
//       --smooth X  --saturation X                actor regularisation (td3.h)
//   run --dagger N       imitate the scripted bot for N rounds (DAgger) from a fresh network ->
//                        models/racer_base[_sN]; --dagger-steps N per round, --bot-skill X
//       --teacher P          imitate model P instead of the bot (it keeps its own sensors)
//       --corner-teacher P   and model P before tight corners (--corner-look M metres, default 110;
//                            0: everywhere) and while sliding, e.g. one that drifts
//       --safety S           drive each choice S seconds ahead in a copy of the world first and
//                            teach one that survives (--safety-noise X, --safety-lateral M)
//   how the driver is wired (saved as <model>_spec; also for --train, --eval and the GUI):
//       --sensors map|onboard   with track points ahead, or only what the car can measure
//       --rate 20|40            decisions per second
//       --steer linear|fine     steering scale, fine: more precise around the centre
//       --train-every N      decisions per network update
//   run --sound-demo F   write the car's sounds to the WAV file F (engine, gears, tires, hits)
//   run --eval N         drive the saved model N tracks (standard + held-out), --laps L
//   run --eval-bot N     the scripted bot through the same environment, for comparison
// Keys and gamepad buttons are listed on screen (H shows them).

// ===================================================================== checks

namespace
{
  // Simple speed controller used by the scripted manoeuvres.
  Controls Cruise(const Vehicle &car, double targetSpeed, double steer)
  {
    double err = targetSpeed - car.ForwardSpeed();
    Controls c;
    c.steer = steer;
    c.throttle = Clamp(err * 0.5, 0, 1);
    c.brake = Clamp(-err * 0.3, 0, 1);
    return c;
  }

  double Kmh(double ms) { return ms * 3.6; }

  // The sound of a scripted drive, heard from behind car 0, without a window or a sound device.
  struct SoundBench
  {
    World world;
    SoundDirector director;
    Synth synth;
    SoundFrame frame;
    std::vector<float> out;   // left, right, ...
    float volume = 1;
    bool playing = true;
    int hits = 0, contacts = 0;   // all / collisions in the last frame
    double hardest = 0;

    SoundBench(const Track &track, int cars) : world(track)
    {
      for (int i = 0; i < cars; i++) world.cars[world.AddCar()].tcsAssist = true;
    }

    // `drive` sets the controls before every frame of 1/60 s.
    void Run(double seconds, const std::function<void(World &, std::vector<Controls> &)> &drive)
    {
      std::vector<Controls> controls(world.cars.size());
      for (int k = 0; k < (int)std::lround(seconds * 60); k++) {
        drive(world, controls);
        world.events.clear();
        if (playing) for (int i = 0; i < 4; i++) world.Step(controls);
        contacts = (int)world.events.size();
        const Vehicle &car = world.cars[0];
        const Vec2 ahead = Rotate(Vec2(1, 0), car.Yaw());
        Listener ear;
        ear.position = car.Position() - ahead * 6;
        ear.velocity = car.Velocity();
        ear.right = Vec2(ahead.y, -ahead.x);
        ear.level = 0.85;
        frame = director.Update(world, 0, ear, world.events, playing, 1.0 / 60);
        for (const HitSound &h : director.hits) { hits++; hardest = std::max(hardest, (double)h.strength); }
        synth.Send(frame, director.hits, volume);
        out.resize(out.size() + 2 * (kSampleRate / 60));
        synth.Render(out.data() + out.size() - 2 * (kSampleRate / 60), kSampleRate / 60);
      }
    }
  };
}

// --sound-demo: half a minute with everything that makes a noise, to listen to without driving.
int WriteSoundDemo(const char *path)
{
  SoundBench b(Track::Oval(), 2);
  World &w = b.world;
  auto put = [&](int car, double s, double lateral, double speed, double degrees) {
    Vec2 t;
    const Vec2 p = w.track.PointAt(s, lateral, &t);
    const double yaw = std::atan2(t.y, t.x) + degrees * kPi / 180;
    w.Place(car, p, yaw);
    w.cars[car].SetVelocity(Rotate(Vec2(speed, 0), yaw), 0);
    w.cars[car].SelectGear();
  };
  auto part = [&](const char *what, double seconds, const std::function<void(World &, std::vector<Controls> &)> &drive) {
    printf("%6.1f s  %s\n", b.out.size() / 2.0 / kSampleRate, what);
    b.Run(seconds, drive);
  };
  using C = std::vector<Controls>;
  put(1, 1500, 0, 0, 0);   // out of earshot
  put(0, 60, 0, 0, 0);
  part("idling", 1.5, [](World &, C &) {});
  part("full throttle through the gears", 10, [](World &, C &c) { c[0] = Controls{0, 1, 0}; });
  part("off the throttle", 2, [](World &, C &c) { c[0] = Controls(); });
  part("hard braking, tires sliding", 2, [](World &, C &c) { c[0] = Controls{0, 0, 1}; });
  put(0, 300, -4, 12, 0);
  w.cars[0].tcsAssist = false;
  part("power slide", 1.6, [](World &, C &c) { c[0] = Controls{0.5, 1, 0}; });
  w.cars[0].tcsAssist = true;
  put(0, 300, -9, 25, 0);
  part("on the grass", 1.5, [](World &w, C &c) { c[0] = Cruise(w.cars[0], 25, 0); });
  put(0, 300, 9.2, 25, 4);
  part("along the wall", 2, [](World &w, C &c) { c[0] = Cruise(w.cars[0], 25, 0.25); });
  put(0, 300, 4, 22, 60);
  part("hard into the wall", 2, [](World &, C &c) { c[0] = Controls(); });
  put(0, 300, 0, 5, 0);
  put(1, 280, 0, 20, 0);
  part("hit from behind by another car", 2.5, [](World &w, C &c) { c[0] = Cruise(w.cars[0], 5, 0); c[1] = Controls(); });
  put(0, 400, -4, 0, 0);
  put(1, 250, 3, 60, 0);
  part("another car comes past at 216 km/h", 5, [](World &w, C &c) { c[0] = Controls(); c[1] = Cruise(w.cars[1], 60, 0); });

  std::vector<short> pcm(b.out.size());
  for (size_t i = 0; i < pcm.size(); i++) pcm[i] = (short)std::lround(32767 * b.out[i]);
  Wave wave{(unsigned)(pcm.size() / 2), (unsigned)kSampleRate, 16, 2, pcm.data()};
  const bool ok = ExportWave(wave, path);
  printf("%s %s\n", ok ? "written:" : "could not write", path);
  return ok ? 0 : 1;
}

int RunChecks()
{
  int failed = 0;
  auto check = [&](bool ok, const char *what, double value) {
    printf("  %-4s %-58s %g\n", ok ? "ok" : "FAIL", what, value);
    failed += !ok;
  };
  const double dt = kPhysicsDt;

  // 1. At rest with no input nothing moves.
  {
    printf("[rest]\n");
    Vehicle car;
    for (int i = 0; i < 2400; i++) car.Step(dt, Controls());
    check(car.Speed() < 1e-9 && std::fabs(car.YawRate()) < 1e-9, "speed after 10 s at rest (m/s)", car.Speed());
    double sum = 0;
    for (int i = 0; i < 4; i++) sum += car.GetWheel(i).load;
    check(std::fabs(sum - car.spec.mass * kGravity) < 1e-6, "sum of wheel loads - weight (N)", sum - car.spec.mass * kGravity);
    double front = car.GetWheel(FL).load + car.GetWheel(FR).load;
    check(std::fabs(front / sum - car.spec.FrontWeightShare()) < 1e-9, "static front weight share", front / sum);
  }

  // 2. Full-throttle acceleration: 0-100 km/h, gear changes, top speed.
  {
    printf("[acceleration, no traction control]\n");
    Vehicle car;
    double t100 = -1, maxRearSlip = 0, topSpeed = 0;
    int maxGear = 1;
    Controls full{0, 1, 0};
    for (int i = 0; i < 240 * 90; i++) {
      car.Step(dt, full);
      if (t100 < 0 && car.ForwardSpeed() >= 100 / 3.6) t100 = car.Time();
      if (car.Time() < 2) maxRearSlip = std::max(maxRearSlip, car.GetWheel(Racer::RL).tire.slipRatio);
      maxGear = std::max(maxGear, car.Gear());
      topSpeed = std::max(topSpeed, car.ForwardSpeed());
    }
    check(t100 > 4.0 && t100 < 9.0, "0-100 km/h (s)", t100);
    check(maxRearSlip > 0.15, "rear wheelspin when launching, max slip ratio", maxRearSlip);
    check(maxGear >= 5, "highest gear reached", maxGear);
    check(Kmh(topSpeed) > 200 && Kmh(topSpeed) < 300, "top speed (km/h)", Kmh(topSpeed));
    check(std::fabs(car.Position().y) < 1e-6 && std::fabs(car.Yaw()) < 1e-9, "straight line: lateral drift (m)", car.Position().y);

    Vehicle tcs;
    tcs.tcsAssist = true;
    double t100tcs = -1, slipTcs = 0;
    for (int i = 0; i < 240 * 15 && t100tcs < 0; i++) {
      tcs.Step(dt, full);
      if (tcs.ForwardSpeed() >= 100 / 3.6) t100tcs = tcs.Time();
      if (tcs.Time() > 0.5 && tcs.Time() < 2) slipTcs = std::max(slipTcs, tcs.GetWheel(Racer::RL).tire.slipRatio);
    }
    check(slipTcs < maxRearSlip, "traction control: max rear slip ratio (0.5-2 s)", slipTcs);
    check(t100tcs > 0, "traction control: 0-100 km/h (s)", t100tcs);
  }

  // 3. Braking from 100 km/h, with and without ABS.
  for (int abs = 0; abs <= 1; abs++) {
    printf("[braking 100-0, %s]\n", abs ? "ABS" : "no ABS");
    Vehicle car;
    car.absAssist = abs;
    car.allowReverse = false;
    car.SetVelocity(Vec2(100 / 3.6, 0), 0);
    double x0 = car.Position().x, peakFront = 0, minOmega = 1e9;
    double staticFront = car.spec.mass * kGravity * car.spec.FrontWeightShare();
    for (int i = 0; i < 240 * 10 && car.ForwardSpeed() > 0.05; i++) {
      car.Step(dt, Controls{0, 0, 1});
      peakFront = std::max(peakFront, car.GetWheel(FL).load + car.GetWheel(FR).load);
      if (car.ForwardSpeed() > 10) minOmega = std::min(minOmega, std::fabs(car.GetWheel(Racer::RL).omega));
    }
    double dist = car.Position().x - x0;
    if (abs) check(dist > 30 && dist < 45, "stopping distance (m)", dist);
    else check(dist > 33 && dist < 60, "stopping distance (m)", dist);
    check(peakFront > staticFront * 1.15, "load moves to the front axle: peak / static", peakFront / staticFront);
    check(std::fabs(car.Position().y) < 0.01, "stays straight: lateral drift (m)", car.Position().y);
  }

  // 4. Coasting: no energy is created.
  {
    printf("[coast]\n");
    Vehicle car;
    car.SetVelocity(Vec2(30, 0), 0);
    double prev = car.Speed(), maxGain = 0;
    for (int i = 0; i < 240 * 10; i++) {
      car.Step(dt, Controls());
      maxGain = std::max(maxGain, car.Speed() - prev);
      prev = car.Speed();
    }
    check(maxGain < 1e-6, "largest speed gain per step while coasting (m/s)", maxGain);
    check(car.Speed() < 30 && car.Speed() > 15, "speed after 10 s coasting from 30 m/s", car.Speed());
  }

  // 5. Low-speed cornering follows the kinematic (Ackermann) yaw rate.
  {
    printf("[kinematic cornering]\n");
    Vehicle car;
    car.SetVelocity(Vec2(5, 0), 0);
    double steer = 0.1;
    for (int i = 0; i < 240 * 8; i++) car.Step(dt, Cruise(car, 5, steer / car.spec.maxSteer));
    double expected = car.ForwardSpeed() * std::tan(car.SteerAngle()) / car.spec.wheelbase;
    check(std::fabs(car.YawRate() / expected - 1) < 0.1, "yaw rate / kinematic yaw rate", car.YawRate() / expected);
  }

  // 6. Skidpad: constant steering, speed ramped up slowly; the lateral acceleration peaks
  //    at the grip limit and the car understeers (front saturates first).
  double skidpad = 0;
  {
    printf("[skidpad]\n");
    Vehicle car;
    car.SetVelocity(Vec2(8, 0), 0);
    double steer = 0.09;   // rad of road-wheel angle
    double target = 8, maxAy = 0, maxSlip = 0;
    for (int i = 0; i < 240 * 60; i++) {
      target += 0.25 * dt;
      car.Step(dt, Cruise(car, target, steer / car.spec.maxSteer));
      maxAy = std::max(maxAy, std::fabs(car.Acceleration().y));
      maxSlip = std::max(maxSlip, std::fabs(car.BodySlip()));
    }
    skidpad = maxAy / kGravity;
    check(skidpad > 0.85 && skidpad < 1.2, "peak lateral acceleration (g)", skidpad);
    check(maxSlip < 0.2, "stays stable (understeer): max body slip (rad)", maxSlip);
  }

  // 7. Mirror symmetry and determinism.
  {
    printf("[symmetry, determinism]\n");
    auto run = [&](double steer) {
      Vehicle car;
      for (int i = 0; i < 240 * 6; i++) car.Step(dt, Controls{steer, 0.6, 0});
      return car;
    };
    Vehicle l = run(0.5), r = run(-0.5), l2 = run(0.5);
    check(std::fabs(l.Position().y + r.Position().y) < 1e-9 && std::fabs(l.Yaw() + r.Yaw()) < 1e-9,
          "left/right mirror error (m)", std::fabs(l.Position().y + r.Position().y));
    check(l.Position().x == l2.Position().x && l.Yaw() == l2.Yaw(), "repeat run is bit-identical", 1);
  }

  // 8. Power oversteer: 80% throttle mid-corner. With the centre of gravity forward the
  //    driven rear wheels carry less load, spin up and the tail steps out; moving it back
  //    gives them more traction.
  {
    printf("[power oversteer]\n");
    auto run = [&](double cgToFront) {
      CarSpec spec;
      spec.cgToFront = cgToFront;
      Vehicle car(spec);
      car.SetVelocity(Vec2(12, 0), 0);
      double maxSlip = 0;
      double steer = 0.182 / spec.maxSteer;
      for (int i = 0; i < 240 * 10; i++) {
        bool floor = car.Time() > 6;
        Controls c = floor ? Controls{steer, 0.8, 0} : Cruise(car, 12, steer);
        car.Step(dt, c);
        if (floor && car.Time() < 7.5) maxSlip = std::max(maxSlip, std::fabs(car.BodySlip()));
      }
      return maxSlip;
    };
    double front = run(1.05), rear = run(1.55);
    check(front > 0.3, "CG forward (60% front): max body slip after 80% throttle (rad)", front);
    check(rear < front / 2, "CG back (40% front): max body slip, much smaller", rear);
  }

  // 9. Reverse: hold the brake at a standstill.
  {
    printf("[reverse]\n");
    Vehicle car;
    for (int i = 0; i < 240 * 4; i++) car.Step(dt, Controls{0, 0, 1});
    check(car.Gear() == -1 && car.ForwardSpeed() < -1, "speed after holding brake 4 s (m/s)", car.ForwardSpeed());
    Vehicle noRev;
    noRev.allowReverse = false;
    for (int i = 0; i < 240 * 4; i++) noRev.Step(dt, Controls{0, 0, 1});
    check(noRev.Gear() == 1 && std::fabs(noRev.ForwardSpeed()) < 1e-9, "allowReverse = false stays put (m/s)", noRev.ForwardSpeed());
  }

  // 9b. Pulling away from a standstill on every surface, with and without traction control
  //     (rolling resistance must not hold the wheels still).
  {
    printf("[pull away]\n");
    SurfaceGrip grip;
    const char *names[3] = {"asphalt", "curb", "grass"};
    WheelSurface surfaces[3] = {grip.asphalt, grip.curb, grip.grass};
    for (int k = 0; k < 3; k++) {
      for (int tcs = 0; tcs <= 1; tcs++) {
        Vehicle car;
        car.tcsAssist = tcs;
        for (WheelSurface &ws : car.surface) ws = surfaces[k];
        for (int i = 0; i < 240 * 3; i++) car.Step(dt, Controls{0, 1, 0});
        char what[80];
        snprintf(what, sizeof what, "%s, TCS %s: speed after 3 s full throttle (m/s)", names[k], tcs ? "on" : "off");
        check(car.ForwardSpeed() > (k == 2 ? 2.5 : 10.0), what, car.ForwardSpeed());   // grass: full wheelspin, ~1.5 m/s^2
      }
    }
    Vehicle rest;
    for (WheelSurface &ws : rest.surface) ws = grip.grass;
    for (int i = 0; i < 240 * 5; i++) rest.Step(dt, Controls());
    check(rest.Speed() < 1e-9, "parked on grass stays put (m/s)", rest.Speed());
  }

  // 9b. Pulling away on full lock: the differential must not lock the rear axle, and the
  //     physics step must be fine enough for it (same result with steps 16 times shorter).
  {
    printf("[pulling away on full lock]\n");
    auto start = [](double throttle, int split, int seconds) {
      Vehicle car;
      car.tcsAssist = true;
      Controls c;
      c.steer = 1;
      c.throttle = throttle;
      for (int i = 0; i < 240 * seconds * split; i++) car.Step(kPhysicsDt / split, c);
      return car.Speed() * 3.6;
    };
    for (double throttle : {0.3, 0.6, 1.0}) {
      char what[96];
      double v = start(throttle, 1, 3), fine = start(throttle, 16, 3);
      snprintf(what, sizeof what, "%.0f%% throttle: speed after 3 s (km/h)", throttle * 100);
      check(v > 10, what, v);
      check(std::fabs(v - fine) < 0.5, "  and with steps 16 times shorter", fine);
    }
    check(start(0.6, 1, 5) > 25, "60% throttle: still gaining after 5 s (km/h)", start(0.6, 1, 5));
    check(start(1.0, 1, 5) > 25, "100% throttle: still gaining after 5 s (km/h)", start(1.0, 1, 5));
  }

  // 10. Keyboard ramps: full value in the expected time, slower steering at speed.
  {
    printf("[keyboard input]\n");
    KeyboardDriver kb;
    KeyboardState k;
    k.throttle = true;
    k.left = true;
    double tThrottle = -1, tSteer = -1;
    for (int i = 1; i <= 120; i++) {
      Controls c = kb.Update(k, 1.0 / 60, 0);
      if (tThrottle < 0 && c.throttle >= 1) tThrottle = i / 60.0;
      if (tSteer < 0 && c.steer >= 1) tSteer = i / 60.0;
    }
    check(std::fabs(tThrottle - 0.4) < 0.05, "throttle 0 -> 1 (s)", tThrottle);
    check(std::fabs(tSteer - 0.4) < 0.05, "steer 0 -> full lock at rest (s)", tSteer);
    KeyboardDriver fast;
    for (int i = 0; i < 6; i++) fast.Update(k, 1.0 / 60, 40);
    check(fast.Current().steer < 0.1, "steer after 0.1 s at 40 m/s", fast.Current().steer);
    k = KeyboardState();
    for (int i = 0; i < 60; i++) kb.Update(k, 1.0 / 60, 0);
    check(kb.Current().steer == 0 && kb.Current().throttle == 0, "released keys return to zero", 0);
  }

  // 10b. Gamepad: fine at speed, full lock when parking, room to catch a slide.
  {
    printf("[gamepad input]\n");
    auto moving = [](double speed, double slip) {   // slip: direction of travel seen from the car (rad)
      Vehicle car;
      car.SetVelocity(Rotate(Vec2(speed, 0), slip), 0);
      car.SelectGear();
      return car;
    };
    const Vehicle still, slow = moving(8, 0), fast = moving(55, 0);
    check(GamepadControls(0.12, -1, -1, fast).steer == 0, "stick inside the dead zone", 0);
    check(GamepadControls(-1, -1, -1, still).steer == 1 && GamepadControls(1, -1, -1, still).steer == -1,
          "full stick at rest: full lock, left positive", GamepadControls(-1, -1, -1, still).steer);
    Controls pedals = GamepadControls(0, 1, 0, still);
    check(pedals.throttle == 1 && std::fabs(pedals.brake - 0.5) < 0.02, "right trigger throttle, left trigger half brake", pedals.brake);
    double half = GamepadSteer(-0.5, fast), full = GamepadSteer(-1, fast);
    check(half > 0.01 && half < 0.06, "half stick at 200 km/h (share of the lock)", half);
    check(full > 0.15 && full < 0.3, "full stick at 200 km/h (share of the lock)", full);
    check(GamepadSteer(-1, slow) > 0.65, "full stick at 29 km/h", GamepadSteer(-1, slow));
    bool rising = true;
    for (int i = 1; i <= 100; i++) rising = rising && GamepadSteer(-i / 100.0, fast) >= GamepadSteer(-(i - 1) / 100.0, fast);
    check(rising, "more stick never steers less", 0);
    // the car travels 0.5 rad to the left of its nose, so left counter-steers
    SteerRange r = GamepadSteerRange(moving(25, 0.5)), straight = GamepadSteerRange(moving(25, 0));
    check(r.left > 0.5 + 0.1, "30 deg slide at 90 km/h: counter-steering range (rad)", r.left);
    check(std::fabs(r.right - straight.right) < 1e-9, "and the other side as when going straight (rad)", r.right);
    // full stick at speed, held: the car turns but does not spin
    Vehicle car = moving(45, 0);
    double most = 0;
    for (int i = 0; i < 240 * 2; i++) {
      car.Step(kPhysicsDt, GamepadControls(-1, -0.4, -1, car));
      most = std::max(most, std::fabs(car.BodySlip()));
    }
    check(car.Yaw() > 0.3 && most < 0.35, "full stick for 2 s from 160 km/h, largest body slip (rad)", most);
    DeviceSelector dev;
    bool ok = !dev.Pad();
    dev.Update(true, false);
    ok = ok && !dev.Pad();
    dev.Update(true, true);     // pad picked up while a key is held
    ok = ok && dev.Pad();
    dev.Update(true, true);     // both held: no flicker
    ok = ok && dev.Pad();
    dev.Update(false, false);   // hands off: stays
    ok = ok && dev.Pad();
    dev.Update(true, false);
    check(ok && !dev.Pad(), "the device used last drives", 0);
  }

  // 10c. Gamepad vibration: quiet on clean asphalt, stronger for harder hits, and it stops.
  {
    printf("[gamepad vibration]\n");
    const double dt = 1.0 / 60;
    auto feel = [&](const Vehicle &car, Surface on, double impulse, bool driving) {   // strongest in half a second
      Rumble r;
      CarStatus st;
      for (Surface &s : st.wheelSurface) s = on;
      RumbleOutput most;
      for (int i = 0; i < 30; i++) {
        RumbleOutput o = r.Update(car, st, i == 0 ? impulse : 0, driving, dt);
        most.low = std::max(most.low, o.low);
        most.high = std::max(most.high, o.high);
      }
      return most;
    };
    Vehicle rest, cruise, spin;
    cruise.SetVelocity(Vec2(30, 0), 0);
    cruise.SelectGear();
    for (int i = 0; i < 240; i++) cruise.Step(kPhysicsDt, Cruise(cruise, 30, 0));
    Controls floor;
    floor.throttle = 1;
    for (int i = 0; i < 120; i++) spin.Step(kPhysicsDt, floor);   // no traction control
    RumbleOutput clean = feel(cruise, Surface::Asphalt, 0, true);
    check(clean.low == 0 && clean.high == 0, "clean asphalt at 108 km/h: nothing", clean.high);
    check(feel(rest, Surface::Grass, 0, true).low == 0, "parked on grass: nothing", 0);
    check(feel(cruise, Surface::Grass, 0, true).low > 0.2, "grass at 108 km/h: low motor", feel(cruise, Surface::Grass, 0, true).low);
    check(feel(cruise, Surface::Curb, 0, true).low > 0.2, "curbs at 108 km/h: low motor", feel(cruise, Surface::Curb, 0, true).low);
    check(feel(spin, Surface::Asphalt, 0, true).high > 0.15, "wheelspin: high motor", feel(spin, Surface::Asphalt, 0, true).high);
    double light = feel(cruise, Surface::Asphalt, 600, true).low, hard = feel(cruise, Surface::Asphalt, 5000, true).low;
    check(light > 0.15 && hard > 2 * light && hard <= 1, "a hard hit is stronger than a light one", hard);
    check(feel(cruise, Surface::Grass, 5000, false).low == 0, "nothing while the pad is not driving", 0);
    Rumble r;
    CarStatus st;
    r.Update(cruise, st, 9000, true, dt);
    RumbleOutput last;
    for (int i = 0; i < 24; i++) last = r.Update(cruise, st, 0, false, dt);
    check(last.low == 0 && last.high == 0, "a jolt is over 0.4 s later, even when paused", last.low);
  }

  // 10d. Sound: the note follows the engine, contacts are sorted, nothing clips or clicks.
  {
    printf("[sound]\n");
    auto steady = [](float rpm, float load, double seconds) {   // one engine, both channels mixed
      Synth synth;
      SoundFrame f;
      f.master = 1;
      f.cars[0].gain = 1;
      f.cars[0].rpm = rpm;
      f.cars[0].load = load;
      synth.Send(f, {}, 1);
      std::vector<float> out(2 * (size_t)(seconds * kSampleRate)), mono;
      synth.Render(out.data(), (int)out.size() / 2);
      for (size_t i = out.size() / 2; i + 1 < out.size(); i += 2) mono.push_back((out[i] + out[i + 1]) / 2);   // settled half
      return mono;
    };
    auto rms = [](const std::vector<float> &x, size_t from = 0) {
      double sum = 0;
      for (size_t i = from; i < x.size(); i++) sum += (double)x[i] * x[i];
      return std::sqrt(sum / std::max<size_t>(1, x.size() - from));
    };
    auto strength = [](const std::vector<float> &x, double hz) {   // of the first four harmonics
      double sum = 0;
      for (int h = 1; h <= 4; h++) {
        double re = 0, im = 0, w = 2 * kPi * hz * h / kSampleRate;
        for (size_t i = 0; i < x.size(); i++) { re += x[i] * std::cos(w * i); im += x[i] * std::sin(w * i); }
        sum += std::hypot(re, im) / x.size();
      }
      return sum;
    };
    for (float rpm : {900.0f, 3000.0f, 6500.0f}) {
      const std::vector<float> x = steady(rpm, 1, 2);
      double best = 0, at = 0;
      for (int k = -8; k <= 8; k++) {
        const double hz = rpm / 20 * (1 + 0.04 * k), s = strength(x, hz);
        if (s > best) { best = s; at = hz; }
      }
      check(std::fabs(at / (rpm / 20) - 1) < 0.01, TextFormat("%.0f rpm sounds at 3 pulses per turn (Hz)", rpm), at);
    }
    check(rms(steady(4000, 1, 1)) > 1.4 * rms(steady(4000, 0, 1)), "full throttle is louder than closed", rms(steady(4000, 1, 1)) / rms(steady(4000, 0, 1)));

    // pulling away and through the gears: the note never falls while the car stays in first
    {
      SoundBench b(Track::Oval(), 1);
      double top = 0, worst = 0;
      bool finite = true;
      b.Run(9, [&](World &w, std::vector<Controls> &c) {
        c[0].throttle = 1;
        if (w.cars[0].Gear() == 1 && !w.cars[0].Shifting()) {
          top = std::max(top, (double)b.frame.cars[0].rpm);
          if (w.time > 0.1) worst = std::max(worst, top - b.frame.cars[0].rpm);
        }
      });
      float peak = 0, step = 0;
      for (size_t i = 0; i < b.out.size(); i++) {
        finite = finite && std::isfinite(b.out[i]);
        peak = std::max(peak, std::fabs(b.out[i]));
        if (i >= 2) step = std::max(step, std::fabs(b.out[i] - b.out[i - 2]));
      }
      check(worst < 400, "first gear: the note does not fall back (rpm)", worst);
      check(finite && peak < 0.9 && peak > 0.1, "0-9 s at full throttle: loudest sample", peak);
      check(step < 0.25, "no clicks: largest jump between two samples", step);
      const size_t before = b.out.size();
      b.playing = false;
      b.Run(0.6, [](World &, std::vector<Controls> &) {});
      std::vector<float> tail(b.out.end() - 2 * kSampleRate / 10, b.out.end());
      check(b.out.size() > before && rms(tail) < 1e-3, "paused: silent after half a second", rms(tail));
      b.playing = true;
      b.volume = 0;
      b.Run(0.3, [](World &, std::vector<Controls> &) {});
      tail.assign(b.out.end() - 2 * kSampleRate / 10, b.out.end());
      check(rms(tail) < 1e-6, "volume 0: silent", rms(tail));
    }

    // along the wall: one blow, then scraping
    auto intoWall = [&](double speed, double degrees, float &scrape) {
      SoundBench b(Track::Oval(), 1);
      Vec2 t;
      const Vec2 p = b.world.track.PointAt(200, 9.2, &t);
      const double yaw = std::atan2(t.y, t.x);
      b.world.Place(0, p, yaw + degrees * kPi / 180);
      b.world.cars[0].SetVelocity(Rotate(Vec2(speed, 0), yaw + degrees * kPi / 180), 0);
      b.world.cars[0].SelectGear();
      int contacts = 0;
      scrape = 0;
      b.Run(1.5, [&](World &, std::vector<Controls> &c) {
        c[0] = Cruise(b.world.cars[0], speed, degrees < 10 ? 0.02 : 0);   // leaning on the wall
        contacts += b.contacts > 0;
        scrape = std::max(scrape, b.frame.scrape);
      });
      check(b.hits >= 1 && b.hits <= 4, TextFormat("%.0f deg into the wall: hits (%d frames of contact)", degrees, contacts), b.hits);
      return b.hardest;
    };
    float scrape = 0, unused = 0;
    const double light = intoWall(25, 4, scrape), hard = intoWall(25, 40, unused);
    check(scrape > 0.2, "rubbing along the wall scrapes", scrape);
    check(hard > 1.5 * light, "a hard hit is stronger than a light one", hard / std::max(1e-9, light));

    // a car that comes past at 60 m/s: high, then low, and from one side
    {
      SoundBench b(Track::Oval(), 2);
      Vec2 t;
      b.world.Place(0, b.world.track.PointAt(300, -4, &t), 0);
      b.world.Place(1, b.world.track.PointAt(200, 3, &t), std::atan2(t.y, t.x));
      b.world.Place(0, b.world.track.PointAt(300, -4), std::atan2(t.y, t.x));
      b.world.cars[1].SetVelocity(t * 60, 0);
      b.world.cars[1].SelectGear();
      float high = 0, low = 9, side = 0;
      b.Run(3, [&](World &w, std::vector<Controls> &c) {
        c[1] = Cruise(w.cars[1], 60, 0);
        high = std::max(high, b.frame.cars[1].pitch);
        low = std::min(low, b.frame.cars[1].pitch);
        if (std::fabs(b.frame.cars[1].pan) > std::fabs(side)) side = b.frame.cars[1].pan;
      });
      check(high > 1.15 && low < 0.9, "passing car: pitch before / after", high / low);
      check(side < -0.2, "passing on the left is heard on the left", side);
    }
  }

  // 11. Tracks: the reference circuit and random ones are valid and reproducible.
  {
    printf("[tracks]\n");
    Track std1 = Track::Standard();
    check(std1.Valid(), "standard track valid, length (m)", std1.length);
    check(std1.minRadius >= std1.wallOffset + 3, "standard track tightest radius (m)", std1.minRadius);
    int valid = 0;
    double minLen = 1e9, maxLen = 0;
    bool repeat = true;
    for (uint32_t seed = 1; seed <= 20; seed++) {
      Track t = Track::Random(seed);
      valid += t.Valid();
      minLen = std::min(minLen, t.length);
      maxLen = std::max(maxLen, t.length);
      if (seed <= 3) repeat = repeat && Track::Random(seed).length == t.length;
    }
    check(valid == 20, "random tracks valid (of 20)", valid);
    printf("       random track lengths %.0f .. %.0f m\n", minLen, maxLen);
    check(repeat, "same seed gives the same track", 1);
    for (bool cw : {false, true}) {
      Track t = Track::Oval(1200, 80, cw);
      double straight = 0, smallest = 1e9, largest = 0;
      bool sign = true;
      for (const TrackPoint &p : t.points) {
        double x = std::fabs(p.pos.x);
        if (x < 590) straight = std::max(straight, std::fabs(p.curvature));
        if (x > 620) {
          double r = 1.0 / std::max(1e-9, std::fabs(p.curvature));
          smallest = std::min(smallest, r);
          largest = std::max(largest, r);
          sign = sign && (p.curvature > 0) != cw;
        }
      }
      check(t.Valid() && std::fabs(t.length - (2400 + 2 * kPi * 80)) < 5, cw ? "oval cw valid, length (m)" : "oval ccw valid, length (m)", t.length);
      check(straight < 1e-3, "  curvature on its straights (1/m)", straight);
      check(sign && smallest > 77 && largest < 83, "  corner radius 80 m, right direction (smallest, m)", smallest);
    }

    double worstS = 0, worstLat = 0;
    for (int i = 0; i < (int)std1.points.size(); i += 7) {
      double s = std1.points[i].s + 0.7;
      Vec2 p = std1.PointAt(s, 3.0);
      TrackProjection pr = std1.Project(p);
      worstS = std::max(worstS, std::fabs(std1.Delta(pr.s, s)));
      worstLat = std::max(worstLat, std::fabs(pr.lateral - 3.0));
    }
    check(worstS < 0.1 && worstLat < 0.1, "projection round trip error (m)", std::max(worstS, worstLat));
    double worstRay = 0;
    for (int i = 0; i < (int)std1.points.size(); i += 13) {
      const TrackPoint &p = std1.points[i];
      worstRay = std::max(worstRay, std::fabs(std1.Raycast(p.pos, p.normal, 200) - std1.wallOffset));
      worstRay = std::max(worstRay, std::fabs(std1.Raycast(p.pos, -p.normal, 200) - std1.wallOffset));
    }
    check(worstRay < 0.3, "sideways ray to the wall - wall offset (m)", worstRay);
  }

  auto kineticEnergy = [](const Vehicle &c) {
    return 0.5 * c.spec.mass * Dot(c.Velocity(), c.Velocity()) + 0.5 * c.YawInertia() * c.YawRate() * c.YawRate();
  };

  // 12. Wall impacts: no energy gain, bounce with restitution, no tunnelling.
  {
    printf("[wall collision]\n");
    World w;
    int i = w.AddCar();
    const TrackPoint &tp = w.track.points[30];   // on the first straight
    double heading = std::atan2(tp.normal.y, tp.normal.x);   // facing the left wall
    {
      Vehicle &car = w.cars[i];
      car.Reset(tp.pos + tp.normal * (w.track.wallOffset - car.spec.BodyFront() + 0.05), heading);
      car.SetVelocity(tp.normal * 20.0, 0.3);
      double ke0 = kineticEnergy(car);
      std::vector<int> scratch;
      CollisionResult r = CollideWalls(car, w.track, w.collision, scratch);
      double ke1 = kineticEnergy(car);
      check(r.contacts > 0 && ke1 <= ke0 * (1 + 1e-9), "one impact: kinetic energy after / before", ke1 / ke0);
      double vn = Dot(car.Velocity(), tp.normal);
      check(vn < 0 && -vn < 0.4 * 20, "one impact: rebound speed (m/s)", -vn);
    }
    // drive into the wall at an angle and keep pushing
    Vehicle &car = w.cars[i];
    car.Reset(tp.pos, std::atan2(tp.tangent.y, tp.tangent.x) + 0.5);
    car.SetVelocity(Rotate(tp.tangent, 0.5) * 25.0, 0);
    double deepest = 0;
    std::vector<Controls> c(1, Controls{0, 1, 0});
    for (int k = 0; k < 240 * 3; k++) {
      w.Step(c);
      Vec2 corners[4];
      w.cars[i].Corners(corners);
      for (const Vec2 &p : corners) {
        TrackProjection pr = w.track.Project(p, w.status[i].hint);
        deepest = std::max(deepest, pr.distance - w.track.wallOffset);
      }
    }
    check(deepest < 0.25, "glancing hit at 25 m/s: deepest corner past the wall (m)", deepest);
    check(w.status[i].wallImpulseTotal > 0, "wall impulse recorded (N s)", w.status[i].wallImpulseTotal);
  }

  // 13. Car-car impacts conserve momentum and push the other car.
  {
    printf("[car collision]\n");
    CarSpec spec;
    Vehicle a(spec), b(spec);
    double len = spec.BodyFront() + spec.BodyRear();
    b.Reset(Vec2(0, 0), 0);
    a.Reset(Vec2(-len + 0.1, 0.4), 0);   // rear-ends b, slightly off-centre
    a.SetVelocity(Vec2(15, 0), 0);
    Vec2 p0 = a.Velocity() * a.spec.mass + b.Velocity() * b.spec.mass;
    double e0 = kineticEnergy(a) + kineticEnergy(b);
    CollisionResult r = CollideCars(a, b, CollisionParams());
    Vec2 p1 = a.Velocity() * a.spec.mass + b.Velocity() * b.spec.mass;
    double e1 = kineticEnergy(a) + kineticEnergy(b);
    check(r.contacts > 0 && (p1 - p0).Length() < 1e-6, "momentum change (kg m/s)", (p1 - p0).Length());
    check(e1 <= e0 * (1 + 1e-9), "kinetic energy after / before", e1 / e0);
    check(b.ForwardSpeed() > 5 && a.ForwardSpeed() < b.ForwardSpeed(), "pushed car speed (m/s)", b.ForwardSpeed());
    check(std::fabs(b.YawRate()) > 0.01, "off-centre hit spins the car (rad/s)", b.YawRate());

    // in the world: a fast car runs into a slow one; they separate, no lasting overlap
    World w;
    w.AddCar();
    w.AddCar();
    const TrackPoint &tp = w.track.points[25];
    double h = std::atan2(tp.tangent.y, tp.tangent.x);
    w.cars[0].Reset(tp.pos + tp.tangent * 20.0, h);
    w.cars[0].SetVelocity(tp.tangent * 5.0, 0);
    w.cars[1].Reset(tp.pos, h);
    w.cars[1].SetVelocity(tp.tangent * 25.0, 0);
    double overlapAtEnd = 0;
    std::vector<Controls> c = {Controls{0, 0.2, 0}, Controls{0, 1, 0}};
    for (int k = 0; k < 240 * 3; k++) w.Step(c);
    Vec2 corners[4];
    w.cars[1].Corners(corners);
    for (const Vec2 &p : corners) {
      double depth;
      Vec2 n;
      if (Detail::PointInBox(w.cars[0], p, depth, n)) overlapAtEnd = std::max(overlapAtEnd, depth);
    }
    check(w.status[0].carImpulseTotal > 1000, "rear-end impulse (N s)", w.status[0].carImpulseTotal);
    check(overlapAtEnd < 0.05, "overlap after 3 s of pushing (m)", overlapAtEnd);
  }

  // 14. The scripted driver laps the tracks without touching the walls.
  {
    printf("[bot laps]\n");
    for (int k = 0; k <= 7; k++) {
      World w(k == 0 ? Track::Standard() : k <= 5 ? Track::Random(k) : Track::Oval(1200, 80, k == 7));
      w.AddCar();
      w.cars[0].tcsAssist = w.cars[0].absAssist = true;
      w.cars[0].allowReverse = false;
      BotDriver bot;
      std::vector<Controls> c(1);
      int target = k == 0 ? 2 : 1;
      for (int step = 0; step < 240 * 400 && w.status[0].lap < target; step++) {
        if (step % 4 == 0) c[0] = bot.Drive(w, 0);
        w.Step(c);
      }
      const CarStatus &st = w.status[0];
      char what[96];
      snprintf(what, sizeof what, "%s %d: %d lap(s), best %.1f s, wall impulse (N s)",
               k == 0 ? "standard" : k <= 5 ? "random" : "oval", k, st.lap, st.bestLap);
      check(st.lap >= target && st.wallImpulseTotal == 0, what, st.wallImpulseTotal);
    }
  }

  // 15. Sensors: wall distances, cars in the rays, track points ahead.
  {
    printf("[sensors]\n");
    World w;
    w.AddCar();
    w.AddCar();
    const TrackPoint &tp = w.track.points[30];   // first straight
    double h = std::atan2(tp.tangent.y, tp.tangent.x);
    w.cars[0].Reset(tp.pos, h);
    w.cars[1].Reset(tp.pos + tp.tangent * 20.0, h);
    w.Step(std::vector<Controls>(2));
    SensorConfig cfg;
    SensorReading r = ReadSensors(w, 0, cfg);
    double left = 0, right = 0, front = 0;
    RayHit frontHit = RayHit::None;
    for (size_t i = 0; i < r.angle.size(); i++) {
      if (std::fabs(r.angle[i] - kPi / 2) < 1e-9) left = r.distance[i];
      if (std::fabs(r.angle[i] + kPi / 2) < 1e-9) right = r.distance[i];
      if (std::fabs(r.angle[i]) < 1e-9) { front = r.distance[i]; frontHit = r.hit[i]; }
    }
    check((int)r.angle.size() == cfg.frontRays + (int)cfg.rearRays.size(), "ray count", (double)r.angle.size());
    check(std::fabs(left - w.track.wallOffset) < 0.5 && std::fabs(right - w.track.wallOffset) < 0.5,
          "side rays to the walls (m)", left);
    double expect = 20 - w.cars[1].spec.BodyRear();
    check(frontHit == RayHit::Car && std::fabs(front - expect) < 0.3, "forward ray hits the car ahead (m)", front);
    check(std::fabs(r.ahead[0].x - cfg.aheadSpacing) < 0.5 && std::fabs(r.ahead[0].y) < 0.5,
          "first track point ahead, forward distance (m)", r.ahead[0].x);
    check(RayCar(w.cars[1].Position(), Vec2(1, 0), w.cars[1]) > 1e17, "ray starting inside a car is ignored", 1);
  }

  // 16. RL environment: observation, action mapping, episode ends, the bot through it.
  {
    printf("[rl environment]\n");
    RaceEnvConfig cfg;
    cfg.trackPool = 3;
    RaceEnv env(cfg, 5);
    double worst = 0;
    bool finite = true;
    for (int e = 0; e < 20; e++) {
      env.Reset();
      for (int k = 0; k < 40; k++) {
        Neural::RowVec o = env.Observe();
        finite = finite && o.allFinite();
        worst = std::max(worst, (double)o.cwiseAbs().maxCoeff());
        Neural::RowVec a(2);
        a << 0.3 * std::sin(k * 0.3), 0.5;
        RaceEnv::StepResult r = env.Step(a);
        if (r.terminal || r.truncated) break;
      }
    }
    check(env.Observe().size() == kMapObservation && finite && worst <= 2.0,
          "observation size 56, finite, |value| <= 2 (largest)", worst);
    Controls c = ActionToControls(ControlsToAction(Controls{-0.4, 0, 0.7}, cfg.driver), cfg.driver);
    check(std::fabs(c.steer + 0.4) < 1e-6 && c.throttle == 0 && std::fabs(c.brake - 0.7) < 1e-6,
          "action <-> controls round trip (brake)", c.brake);

    // full throttle straight at the wall -> crash in stage 1
    RaceEnvConfig one = cfg;
    one.trackPool = 0;
    RaceEnv crash(one, 1);
    crash.ResetOn(Track::Standard(), false);
    const TrackPoint &side = crash.world.track.points[30];
    crash.world.Place(0, side.pos, std::atan2(side.tangent.y, side.tangent.x) - kPi / 2);
    Neural::RowVec full(2);
    full << 0, 1;
    RaceEnv::StepResult r;
    for (int k = 0; k < 400 && !r.terminal; k++) r = crash.Step(full);
    check(r.terminal && std::string(r.reason) == "crash", "full throttle at the wall ends in a crash (s)", crash.Time());
    check(r.reward < -5, "crash reward", r.reward);

    // standing on the brake from the grid -> stuck
    crash.ResetOn(Track::Standard(), false);
    Neural::RowVec hold(2);
    hold << 0, -1;
    r = RaceEnv::StepResult();
    for (int k = 0; k < 400 && !r.terminal; k++) r = crash.Step(hold);
    check(r.terminal && std::string(r.reason) == "stuck" && std::fabs(crash.Time() - 4.05) < 0.11,
          "holding the brake: stuck after (s)", crash.Time());

    // the bot through the environment (20 Hz decisions, no assists) and its rewards
    RaceEnv drive(one, 1);
    drive.cfg.lapsToFinish = 1;
    drive.cfg.episodeTime = 300;
    drive.ResetOn(Track::Standard(), false);
    BotDriver bot;
    double ret = 0;
    long steps = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (r = RaceEnv::StepResult(); !r.terminal && !r.truncated; steps++) {
      r = drive.Step(ControlsToAction(bot.Drive(drive.world, 0), drive.cfg.driver));
      drive.Observe();
      ret += r.reward;
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const CarStatus &st = drive.world.status[0];
    char what[96];
    snprintf(what, sizeof what, "bot lap at 20 Hz without assists (%s, %.1f s), wall (N s)", r.reason, st.bestLap);
    check(st.lap >= 1, what, st.wallImpulseTotal);
    check(ret > 0.1 * drive.world.track.length * 0.9, "return of one lap (about 0.1 / m)", ret);
    printf("       environment speed: %.0f decisions/s (%.0f x real time)\n", steps / secs, steps * drive.cfg.driver.Dt() / secs);

    // starts before tight corners: moving fast, on the road, and the corner lies ahead
    {
      RaceEnvConfig fcfg;
      fcfg.stage = 2;
      fcfg.trackPool = 12;
      fcfg.standardShare = 0;
      fcfg.fastCorners = 1.0;
      RaceEnv fenv(fcfg, 31);
      BotDriver fbot;
      fbot.yawDamping = 0.2;
      fbot.calmSpeed = 30;
      bool ok = fenv.FastCornerCount() > 0;
      double slowest = 1e9, fastest = 0;
      int lost = 0;
      for (int e = 0; e < 60; e++) {
        fenv.Reset();
        const CarStatus &fst = fenv.world.status[0];
        double tight = 0, v0 = fenv.world.cars[0].Speed();
        for (int d = 58; d <= 132; d++) tight = std::max(tight, std::fabs(fenv.world.track.At(fst.hint + d).curvature));
        ok = ok && tight >= 1.0 / 25 && std::fabs(fst.lateral) < 4;
        slowest = std::min(slowest, v0);
        fastest = std::max(fastest, v0);
        for (int k = 0; k < 200; k++) {
          RaceEnv::StepResult fr = fenv.Step(ControlsToAction(fbot.Drive(fenv.world, 0), fcfg.driver));
          if (fr.terminal || fr.truncated) { lost += fr.terminal; break; }
        }
      }
      check(ok && slowest > 5 && fastest > 110 / 3.6, "fast starts lead to a tight corner (fastest, km/h)", fastest * 3.6);
      check(lost <= 9, "the bot gets round from nearly all of them (lost of 60)", lost);
    }

    // a copied moment continues exactly like the original
    {
      RaceEnvConfig ccfg;
      ccfg.trackPool = 3;
      RaceEnv original(ccfg, 37);
      ccfg.trackPool = 0;
      RaceEnv copy(ccfg, 38);
      BotDriver cbot;
      double off = 0;
      for (int e = 0; e < 5; e++) {
        original.Reset();
        for (int k = 0; k < 20; k++) original.Step(ControlsToAction(cbot.Drive(original.world, 0), ccfg.driver));
        copy.CopyStateFrom(original);
        for (int k = 0; k < 40; k++) {
          Neural::RowVec ca = ControlsToAction(cbot.Drive(original.world, 0), ccfg.driver);
          RaceEnv::StepResult r1 = original.Step(ca), r2 = copy.Step(ca);
          off = std::max({off, std::fabs(r1.reward - r2.reward), (original.world.cars[0].Position() - copy.world.cars[0].Position()).Length(),
                          (double)(original.Observe() - copy.Observe()).cwiseAbs().maxCoeff()});
        }
      }
      check(off == 0, "a copied environment continues like the original", off);
    }

    // recovery and mid-drift random starts stay inside the walls and cover both modes
    {
      RaceEnvConfig rcfg = cfg;
      rcfg.stage = 2;
      RaceEnv renv(rcfg, 17);
      bool allInside = true;
      int recoveryStarts = 0, driftStarts = 0;
      for (int e = 0; e < 120; e++) {
        renv.Reset();
        const CarStatus &rst = renv.world.status[0];
        const Vehicle &rcar = renv.world.cars[0];
        if (std::fabs(rst.lateral) >= renv.world.track.wallOffset - 1.5) allInside = false;
        if (rcar.Speed() < 3.5 && std::fabs(rst.headingError) >= 0.35) recoveryStarts++;
        if (rcar.Speed() >= 10.0 && std::fabs(rcar.BodySlip()) >= 0.20) driftStarts++;
      }
      check(allInside && recoveryStarts > 0 && driftStarts > 0,
            "random starts inside walls with recovery & drift modes", recoveryStarts + driftStarts);
    }

    // hard starts: inside the walls, both kinds, the preloaded pedals visible to the policy,
    // and none of them hopeless (the bot drives on from nearly all)
    {
      RaceEnvConfig hcfg = cfg;
      hcfg.stage = 2;
      hcfg.hardStarts = 1.0;
      RaceEnv henv(hcfg, 29);
      BotDriver hbot;
      bool inside = true, visible = true;
      int fast = 0, stopped = 0, gas = 0, brake = 0, crashed = 0;
      for (int e = 0; e < 100; e++) {
        henv.Reset();
        const CarStatus &hst = henv.world.status[0];
        inside = inside && std::fabs(hst.lateral) < henv.world.track.wallOffset - 1.5;
        (henv.world.cars[0].Speed() > 5 ? fast : stopped)++;
        gas += henv.pedals.out.throttle > 0;
        brake += henv.pedals.out.brake > 0;
        Neural::RowVec o = henv.Observe();
        visible = visible && std::fabs(o(46) - henv.pedals.out.throttle) < 1e-6 && std::fabs(o(47) - henv.pedals.out.brake) < 1e-6;
        if (henv.world.cars[0].Speed() > 5) {
          RaceEnv::StepResult hr;
          for (int k = 0; k < 120 && !hr.terminal; k++) hr = henv.Step(ControlsToAction(hbot.Drive(henv.world, 0), hcfg.driver));
          crashed += hr.terminal;
        }
      }
      check(inside && visible && fast > 30 && stopped > 30 && gas > 10 && brake > 10,
            "hard starts of 100: arriving fast", fast);
      check(crashed <= fast / 10, "  of those the bot fails to take", crashed);
    }

    // ovals in the training pool: drawn at about their share, both directions
    {
      RaceEnvConfig ocfg = cfg;
      ocfg.ovalShare = 0.5;
      ocfg.hairpinShare = 0.5;
      RaceEnv oenv(ocfg, 23);
      int left = 0, right = 0;
      bool valid = true;
      for (const Track &t : oenv.Ovals()) valid = valid && t.Valid();
      for (int e = 0; e < 200; e++) {
        oenv.Reset();
        for (size_t i = 0; i < oenv.Ovals().size(); i++)
          if (oenv.world.track.length == oenv.Ovals()[i].length) (i % 2 ? right : left)++;
      }
      check(valid && left > 25 && right > 25 && left + right > 70 && left + right < 130,
            "oval episodes of 200 at share 0.5, both directions", left + right);
    }

    // weaving on a straight costs reward; the same inputs in a corner don't
    {
      RaceEnvConfig wcfg = one;
      wcfg.stage = 2;
      wcfg.straightSteer = 0.2;
      wcfg.straightYaw = 0.2;
      RaceEnv wenv(wcfg, 3);
      wenv.ResetOn(Track::Oval(1200, 80), false);
      const Track &tr = wenv.world.track;
      auto cost = [&](int idx) {
        const TrackPoint &p = tr.At(idx);
        wenv.world.Place(0, p.pos, std::atan2(p.tangent.y, p.tangent.x));
        wenv.world.cars[0].SetVelocity(p.tangent * 20.0, 0.5);
        double s = 0;
        for (auto &t : ComputeStepRewardTerms(wenv.world.cars[0], wenv.world.status[0], tr, wcfg, 1.0, 0, 0.5, 0, 0))
          if (t.first == "straight" || t.first == "sway") s += t.second;
        return s;
      };
      double onStraight = cost(200), inCorner = cost((1160 + 120) / 2);
      check(std::fabs(onStraight + 0.1) < 1e-9 && inCorner == 0, "steering and swaying on a straight is penalised", onStraight);
    }

    // the on-board driver: its action scale inverts, nothing hidden is observed, the same drive
    // earns the same reward at 40 Hz, and its spec survives a file
    {
      DriverSpec on;
      bool parsed = on.Set("sensors", "onboard") && on.Set("rate", "40") && on.Set("steer", "fine") && !on.Set("rate", "37");
      const std::string tmp = "bin/check_driver";
      on.Save(tmp);
      DriverSpec back = DriverSpec::Load(tmp), none = DriverSpec::Load(tmp + "_missing");
      std::remove((tmp + "_spec").c_str());
      check(parsed && back.onboard && back.fineSteer && back.substeps == 6 && !none.onboard && !none.fineSteer && none.substeps == 12,
            "driver spec: saved, loaded, default without a file", back.substeps);
      double worstSteer = 0;
      for (double x = -1; x <= 1.0001; x += 0.05) worstSteer = std::max(worstSteer, std::fabs(on.SteerFromAction(on.ActionFromSteer(x)) - x));
      check(worstSteer < 1e-9, "fine steering scale round trip (largest error)", worstSteer);

      RaceEnvConfig ocfg = one;
      ocfg.driver = on;
      RaceEnv oenv(ocfg, 11);
      double big = 0;
      bool good = true;
      for (int e = 0; e < 20; e++) {
        oenv.Reset();
        for (int k = 0; k < 60; k++) {
          Neural::RowVec o = oenv.Observe();
          good = good && o.allFinite() && o.size() == kOnboardObservation;
          big = std::max(big, (double)o.cwiseAbs().maxCoeff());
          Neural::RowVec a(2);
          a << 0.4 * std::sin(k * 0.2), 0.5;
          if (oenv.Step(a).terminal) break;
          Neural::RowVec next = oenv.Observe();
          good = good && next.tail(2) == a;
        }
      }
      check(good && big <= 2.0, "on-board observation: size 44, finite, <= 2, ends with the last action", big);

      SensorConfig sc = AiSensorConfig(on);
      SensorReading sr = ReadSensors(oenv.world, 0, sc);
      bool sorted = sr.angle.size() == 23 && sr.ahead.empty() && sr.far.empty();
      for (int i = 1; i < 21; i++) sorted = sorted && sr.angle[i] < sr.angle[i - 1];
      check(sorted, "on-board sensors: 21 + 2 rays, no track points", (double)sr.angle.size());

      // the bot over the same 30 s at both rates, with every per-decision term switched on
      auto drive30 = [&](const DriverSpec &d) {
        RaceEnvConfig c = one;
        c.stage = 2;
        c.driver = d;
        c.straightYaw = 0.2;
        c.straightSteer = 5;
        RaceEnv e(c, 1);
        e.ResetOn(Track::Standard(), false);
        BotDriver b;
        double other = 0, all = 0;
        while (e.Time() < 30) {
          all += e.Step(ControlsToAction(b.Drive(e.world, 0), d)).reward;
          for (auto &t : e.terms) if (t.first != "progress" && t.first != "drift") other += t.second;
        }
        return std::make_pair(all, other);
      };
      auto slow = drive30(DriverSpec()), fast = drive30(on);
      check(std::fabs(fast.first - slow.first) < 0.03 * slow.first && std::fabs(fast.second - slow.second) < 0.25 * std::fabs(slow.second),
            "30 s of the bot earn the same at 20 and 40 Hz (ratio)", fast.first / slow.first);
      printf("       penalties %.2f at 20 Hz, %.2f at 40 Hz\n", slow.second, fast.second);
    }

    // a model with fewer state values loads into a wider agent and acts the same
    {
      RL::Td3Config nc;
      nc.stateSize = 4; nc.actionSize = 2; nc.hidden = 8;
      RL::Td3Agent narrow(nc);
      const std::string tmp = "bin/check_widen";
      narrow.Save(tmp);
      nc.stateSize = 7;
      RL::Td3Agent wide(nc);
      bool loaded = wide.Load(tmp);
      Neural::RowVec s4 = Neural::Core::RandomMatrix(1, 4, -1, 1), s7 = Neural::Core::RandomMatrix(1, 7, -1, 1);
      s7.head(4) = s4;
      Neural::RowVec a = narrow.Act(s4, false);
      double diff = loaded ? (a - wide.Act(s7, false)).cwiseAbs().maxCoeff() + std::fabs(narrow.Q(s4, a) - wide.Q(s7, a)) : 1;
      for (const char *part : {"_actor", "_critic1", "_critic2"}) std::remove((tmp + part).c_str());
      check(loaded && diff < 1e-5, "a 4-value model acts the same in a 7-value agent", diff);
    }

    // actor regularisation frees a saturated actor (its Q gradient is ~0 there)
    {
      Neural::Core::Seed(1);
      RL::Td3Config tc;
      tc.stateSize = 2; tc.actionSize = 1; tc.hidden = 16; tc.batchSize = 32; tc.warmup = 64;
      tc.actorSmooth = 0.1; tc.actorSaturation = 0.01;
      RL::Td3Agent a(tc);
      Neural::Mat S = Neural::Core::RandomMatrix(256, 2, -1, 1);
      Neural::Mat A = Neural::Mat::Constant(256, 1, 0.9999);
      a.PretrainActor(S, A, 300, 3e-3, 32);
      auto mean = [&]() { double m = 0; for (int i = 0; i < 64; i++) m += std::atanh(std::min(1 - 1e-7, (double)std::fabs(a.Act(S.row(i), false)(0)))) / 64; return m; };
      double before = mean();
      for (int i = 0; i < 256; i++) a.Remember({S.row(i), A.row(i), 0.0, S.row((i + 1) % 256), false});
      for (int i = 0; i < 1500; i++) a.Train();
      double after = mean();
      check(before > 3.0 && after < before - 0.3 && std::isfinite(after), "saturated actor is pulled back (|z| after)", after);
      printf("       |z| before %.2f\n", before);
    }

    // finishing every track beats not finishing, also with many tracks
    {
      EvalSummary all, most;
      all.tracks.resize(22);
      most.tracks.resize(22);
      all.finished = 22; all.completion = 1.0; all.lapTimeSum = 1100;
      most.finished = 21; most.completion = 0.99; most.lapTimeSum = 900;
      check(all.Score(2, 0) > most.Score(2, 0) + 100, "score: 22 of 22 tracks beats 21 of 22 (margin)", all.Score(2, 0) - most.Score(2, 0));
    }

    // the anchor holds an actor whose critics are still random, where plain TD3 drifts away
    {
      auto drift = [](double weight) {
        Neural::Core::Seed(3);
        RL::Td3Config tc;
        tc.stateSize = 3; tc.actionSize = 2; tc.hidden = 16; tc.batchSize = 32; tc.warmup = 64; tc.anchorWeight = weight;
        RL::Td3Agent a(tc);
        a.SetAnchor();
        Neural::Mat S = Neural::Core::RandomMatrix(128, 3, -1, 1), A(128, 2);
        for (int i = 0; i < 128; i++) {
          A.row(i) = a.Act(S.row(i), false);
          a.Remember({S.row(i), A.row(i), S(i, 0), S.row((i + 1) % 128), false});
        }
        for (int i = 0; i < 1000; i++) a.Train();
        double d = 0;
        for (int i = 0; i < 128; i++) d += (a.Act(S.row(i), false) - A.row(i)).cwiseAbs().mean() / 128;
        return d;
      };
      double free = drift(0), held = drift(5);
      check(held < 0.15 && held < 0.5 * free, "anchored actor stays near its start (mean action change)", held);
      printf("       without the anchor %.3f\n", free);
    }

    // drift reward: positive in a corner with matching slip, zero on a straight or reversed slip
    {
      RaceEnvConfig dcfg = one;
      dcfg.stage = 2;
      RaceEnv denv(dcfg, 3);
      denv.ResetOn(Track::Standard(), false);
      const Track &tr = denv.world.track;
      int cornerIdx = -1, straightIdx = -1;
      for (int i = 0; i < (int)tr.points.size(); i++) {
        double k = std::fabs(tr.At(i).curvature);
        if (cornerIdx < 0 && k >= 0.02) cornerIdx = i;
        if (straightIdx < 0 && k < 1e-4 && std::fabs(tr.At(i + 6).curvature) < 1e-4) straightIdx = i;
      }
      const TrackPoint &cp = tr.At(cornerIdx);
      double vdir = std::atan2(cp.tangent.y, cp.tangent.x);
      double dir = cp.curvature >= 0 ? 1.0 : -1.0;
      denv.world.Place(0, cp.pos, vdir + dir * 0.40);
      denv.world.cars[0].SetVelocity(Rotate(Vec2(1, 0), vdir) * 18.0, 0.0);
      double qCorner = DriftQuality(denv.world.cars[0], denv.world.status[0], tr, denv.cfg);
      denv.world.Place(0, cp.pos, vdir - dir * 0.40);
      denv.world.cars[0].SetVelocity(Rotate(Vec2(1, 0), vdir) * 18.0, 0.0);
      double qWrong = DriftQuality(denv.world.cars[0], denv.world.status[0], tr, denv.cfg);
      const TrackPoint &sp = tr.At(straightIdx);
      double sdir = std::atan2(sp.tangent.y, sp.tangent.x);
      denv.world.Place(0, sp.pos, sdir + 0.40);
      denv.world.cars[0].SetVelocity(Rotate(Vec2(1, 0), sdir) * 18.0, 0.0);
      double qStraight = DriftQuality(denv.world.cars[0], denv.world.status[0], tr, denv.cfg);
      check(qCorner > 0.9 && qWrong == 0.0 && qStraight == 0.0,
            "drift quality: corner > 0.9, wrong-way & straight == 0", qCorner);
    }
  }

  printf("%s: %d failed check(s)\n", failed ? "FAILED" : "PASSED", failed);
  return failed;
}

// ===================================================================== race GUI

namespace
{
  struct GuiOptions
  {
    long trackSeed = -1;   // -1: the standard circuit
    int oval = 0;          // 1: the oval, -1: clockwise
    TrainOptions reward;   // reward overrides, so the AI panel shows what a model was trained on
    int bots = 3;
    bool spectate = false;
    bool startAi = false;  // --ai: start with the loaded TD3 model driving the player car
    std::string model;     // --model PREFIX: override automatic model lookup
    int hidden = 256;      // --hidden N: network width matching the checkpoint
    std::string shot;      // --shot FILE: save a screenshot after a few seconds and quit
    int shotCam = -1;      // --cam N: start in camera mode N (0 god, 1 chase, 2 top, 3 hood)
    double shotTime = 6.0;
    int graphics = -1;     // --graphics low|medium|high: this preset instead of the saved settings
    bool menu = false;     // --menu: start with the graphics menu open
  };

  const Color kPaints[8] = {{200, 40, 45, 255}, {40, 90, 200, 255}, {240, 190, 40, 255}, {40, 160, 90, 255},
                            {240, 120, 30, 255}, {130, 60, 180, 255}, {30, 170, 190, 255}, {235, 235, 235, 255}};

  // Recent path of every car, coloured by speed (god / top views).
  class Trails
  {
  public:
    void Update(const World &w)
    {
      if (m_points.size() != w.cars.size()) m_points.assign(w.cars.size(), {});
      for (size_t i = 0; i < w.cars.size(); i++) {
        auto &q = m_points[i];
        Vec2 p = w.cars[i].Position();
        if (!q.empty() && (p - q.back().pos).Length() > 25) q.clear();   // respawned
        if (q.empty() || w.time - q.back().t >= 0.1) q.push_back({p, w.cars[i].Speed(), w.time});
        while (!q.empty() && w.time - q.front().t > 8.0) q.pop_front();
      }
    }
    void Draw() const
    {
      rlBegin(RL_TRIANGLES);
      for (const auto &q : m_points) {
        for (size_t k = 1; k < q.size(); k++) {
          Vec2 a = q[k - 1].pos, b = q[k].pos, d = b - a;
          double l = d.Length();
          if (l < 1e-3) continue;
          Vec2 n = Vec2(-d.y, d.x) * (0.3 / l);
          Color c = Ui::SpeedColor(q[k].speed);
          c.a = (unsigned char)(70 + 150 * k / q.size());
          rlColor4ub(c.r, c.g, c.b, c.a);
          Vector3 p0 = To3(a + n, 0.06), p1 = To3(b + n, 0.06), p2 = To3(b - n, 0.06), p3 = To3(a - n, 0.06);
          rlVertex3f(p0.x, p0.y, p0.z); rlVertex3f(p1.x, p1.y, p1.z); rlVertex3f(p2.x, p2.y, p2.z);
          rlVertex3f(p0.x, p0.y, p0.z); rlVertex3f(p2.x, p2.y, p2.z); rlVertex3f(p3.x, p3.y, p3.z);
        }
      }
      rlEnd();
    }

  private:
    struct Point { Vec2 pos; double speed, t; };
    std::vector<std::deque<Point>> m_points;
  };

  void DrawRays3D(const Vehicle &car, const SensorReading &sr)
  {
    Vector3 o = To3(car.Position(), 0.6);
    for (size_t i = 0; i < sr.distance.size(); i++) {
      Vec2 d = Rotate(Vec2(1, 0), car.Yaw() + sr.angle[i]);
      Vector3 e = To3(car.Position() + d * sr.distance[i], 0.6);
      Color c = sr.hit[i] == RayHit::Car ? Color{255, 60, 60, 255}
              : sr.hit[i] == RayHit::Wall ? Color{255, 170, 40, 255} : Color{150, 160, 170, 255};
      DrawLine3D(o, e, c);
      if (sr.hit[i] != RayHit::None) DrawCube(e, 0.35f, 0.35f, 0.35f, c);
    }
    for (const Vec2 &p : sr.ahead) DrawCube(To3(car.Position() + Rotate(p, car.Yaw()), 0.3), 0.5f, 0.5f, 0.5f, Color{80, 220, 230, 255});
  }

  // Where the sound is heard: at the camera, or in the overviews at the place it looks at.
  Listener ListenFrom(const CameraRig &rig, const Vehicle &selected)
  {
    Listener ear;
    ear.atCar = rig.AtCar();
    ear.level = rig.mode == CamMode::Hood ? 1.0 : ear.atCar ? 0.85 : 0.6;
    const Vector3 at = ear.atCar ? rig.cam.position : rig.cam.target;
    ear.position = Vec2(at.x, -at.z);
    ear.velocity = selected.Velocity();
    const Vector3 r = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(rig.cam.target, rig.cam.position), rig.cam.up));
    ear.right = Vec2(r.x, -r.z);
    return ear;
  }

  struct ViewToggles
  {
    bool hud = true, trails = true, rays = false;
  };
}

int RunGui(const GuiOptions &opt)
{
  GraphicsSettings gfx = opt.graphics < 0 ? LoadGraphics() : GraphicsSettings::Preset(opt.graphics);
  if (opt.graphics >= 0) gfx.KeepOthers(LoadGraphics());
  SetConfigFlags((gfx.antialias ? FLAG_MSAA_4X_HINT : 0) | FLAG_VSYNC_HINT | FLAG_WINDOW_RESIZABLE);
  InitWindow(1440, 900, "Racer");
  SetTargetFPS(60);
  {
    // The layout is designed for 1440 x 900 logical pixels: on a scaled display (e.g.
    // 150%) open the window that much larger, as far as the monitor allows.
    float dpi = std::max(1.0f, GetWindowScaleDPI().x);
    int mon = GetCurrentMonitor();
    float mw = (float)GetMonitorWidth(mon), mh = (float)GetMonitorHeight(mon);
    float w = 1440 * dpi, h = 900 * dpi;
    float fit = std::min({1.0f, 0.92f * mw / w, 0.85f * mh / h});
    if (fit * dpi > 1.0f && mw > 0 && mh > 0) {
      SetWindowSize((int)(w * fit), (int)(h * fit));
      SetWindowPosition((int)(mw - w * fit) / 2, (int)(mh - h * fit) / 2);
    }
  }
  rlSetClipPlanes(0.3, 6000.0);

  Track track = opt.oval ? Track::Oval(1200, 80, opt.oval < 0) : opt.trackSeed < 0 ? Track::Standard() : Track::Random((uint32_t)opt.trackSeed);
  World world(track);
  std::vector<BotDriver> bots;
  std::vector<std::string> names;
  std::mt19937 rng(opt.trackSeed < 0 ? 7 : (uint32_t)opt.trackSeed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  int nBots = std::max(opt.spectate ? 1 : 0, opt.bots);
  for (int i = 0; i < nBots; i++) {
    int c = world.AddCar();
    Vehicle &car = world.cars[c];
    car.tcsAssist = car.absAssist = true;
    car.allowReverse = false;
    BotDriver b;
    b.skill = 0.92 + 0.1 * u(rng);
    b.lane = (u(rng) - 0.5) * 3.0;
    bots.push_back(b);
    names.push_back(TextFormat("BOT %d", i + 1));
  }
  int player = -1;
  if (!opt.spectate) {
    player = world.AddCar();
    world.cars[player].tcsAssist = world.cars[player].absAssist = true;
    names.push_back("YOU");
  }

  Scene scene;
  scene.Build(world.track, opt.trackSeed < 0 ? 0 : (uint32_t)opt.trackSeed);
  std::vector<CarModel> models(world.cars.size());
  std::vector<Color> colors(world.cars.size());
  for (size_t i = 0; i < models.size(); i++) {
    CarLook look;
    look.paint = (int)i == player ? kPaints[0] : kPaints[1 + i % 7];
    look.stripe = (look.paint.r + look.paint.g + look.paint.b > 600) ? Color{30, 30, 30, 255} : Color{245, 245, 245, 255};
    colors[i] = look.paint;
    models[i].Load(world.cars[i].spec, look, scene.shader);
  }
  Effects fx;
  fx.Load();
  Minimap minimap;
  minimap.Build(world.track);
  Telemetry telemetry;
  Trails trails;
  SensorConfig sensorCfg;
  AiInfo noAi;
  AiInfo aiInfo;
  std::string modelPrefix = FindRacerModel(opt.model);
  const DriverSpec aiSpec = opt.reward.Driver(modelPrefix);
  const SensorConfig aiSensorCfg = AiSensorConfig(aiSpec);
  std::unique_ptr<RL::Td3Agent> aiAgent;
  std::string aiLabel;
  if (!opt.model.empty() && modelPrefix.empty()) {
    fprintf(stderr, "GUI: requested model %s_actor not found (AI disabled)\n", opt.model.c_str());
  }
  else if (!modelPrefix.empty()) {
    auto agent = std::make_unique<RL::Td3Agent>(RacerTd3Config(opt.hidden, 0.0, aiSpec));
    if (LoadRacerAgent(*agent, modelPrefix, aiSpec)) {
      agent->randomWarmup = false;
      aiAgent = std::move(agent);
      size_t slash = modelPrefix.find_last_of("/\\");
      aiLabel = slash == std::string::npos ? modelPrefix : modelPrefix.substr(slash + 1);
      printf("GUI loaded AI model: %s (%s)\n", modelPrefix.c_str(), aiSpec.Describe().c_str());
    }
  }
  RaceEnvConfig aiRewardCfg = StageConfig(modelPrefix.find("_c1") != std::string::npos ? 1 : 2, aiSpec);
  opt.reward.Apply(aiRewardCfg);
  PedalRamp aiPedals;
  Controls aiTarget;
  Neural::RowVec aiLastAction = Neural::RowVec::Zero(kActionSize);
  bool aiActive = false;
  bool savedTcs = true, savedAbs = true, savedRev = true;
  int aiSubstep = 0;
  double aiStepStartProgress = player >= 0 ? world.status[player].progress : 0.0;
  double aiStepWall = 0.0;
  double aiPrevSteer = 0.0;
  double aiPrevPedal = 0.0;

  auto stepAiDecision = [&]() {
    SensorReading sr = ReadSensors(world, player, aiSensorCfg);
    Neural::RowVec obs = BuildObservation(aiSpec, world, player, sr, aiSensorCfg, aiPedals.out, aiLastAction);
    Neural::RowVec act = aiAgent->Act(obs, false);
    aiTarget = ActionToControls(act, aiSpec);
    aiLastAction = act;
    aiInfo.attached = true;
    aiInfo.name = aiLabel;
    aiInfo.observation.assign(obs.data(), obs.data() + obs.size());
    aiInfo.action = {aiTarget.steer, aiTarget.throttle, aiTarget.brake};
    aiInfo.q = aiAgent->Q(obs, act);
    aiStepStartProgress = world.status[player].progress;
    aiStepWall = 0.0;
  };

  auto setAiActive = [&](bool on) {
    if (player < 0 || !aiAgent || on == aiActive) return;
    Vehicle &pc = world.cars[player];
    if (on) {
      savedTcs = pc.tcsAssist;
      savedAbs = pc.absAssist;
      savedRev = pc.allowReverse;
      pc.tcsAssist = false;
      pc.absAssist = false;
      pc.allowReverse = false;
      aiPedals.Reset();
      aiTarget = Controls();
      aiLastAction.setZero();
      aiSubstep = 0;
      aiPrevSteer = 0.0;
      aiPrevPedal = 0.0;
      aiInfo = AiInfo();
      names[player] = "AI";
      aiActive = true;
      stepAiDecision();
    }
    else {
      pc.tcsAssist = savedTcs;
      pc.absAssist = savedAbs;
      pc.allowReverse = savedRev;
      names[player] = "YOU";
      aiActive = false;
      aiInfo = AiInfo();
    }
  };
  if (opt.startAi && player >= 0 && aiAgent) setAiActive(true);
  RenderTexture2D pipTex{};   // sized to the UI scale below
  bool uiAuto = true;
  float uiManual = 1.0f;

  KeyboardDriver keyboard;
  Gamepad pad;
  DeviceSelector device;   // keyboard or gamepad, whichever was used last
  Rumble rumble;
  XInputMotors motors;
  Speaker speaker;
  SoundDirector director;
  bool muted = false;      // key M
  std::vector<ImpactEvent> impacts;   // of this frame
  if (opt.shot.empty() && !speaker.Open()) TraceLog(LOG_WARNING, "no sound device: driving without sound");
  std::string notice;      // short message at the top of the window
  double noticeUntil = 0;
  auto say = [&](const std::string &text, double seconds) { notice = text; noticeUntil = GetTime() + seconds; };
  CameraRig rig, pipRig(50);   // the small picture needs a closer top view
  rig.mode = player >= 0 ? CamMode::Chase : CamMode::God;
  if (opt.shotCam >= 0) rig.mode = (CamMode)std::min(opt.shotCam, kCamModes - 1);
  int selected = player >= 0 ? player : 0;
  std::vector<double> stuck(world.cars.size(), 0.0);
  std::vector<Controls> controls(world.cars.size());
  ViewToggles show;
  // Open panels per camera mode: in the god and top views the road runs in every direction,
  // and the hood view is for driving, so the two large analysis panels start closed there.
  PanelToggles panelSets[kCamModes];
  for (CamMode m : {CamMode::God, CamMode::Top, CamMode::Hood}) panelSets[(int)m].tires = panelSets[(int)m].sensors = false;
  bool paused = false, help = false;
  GraphicsMenu menu;
  menu.open = opt.menu;
  RenderTexture2D sceneTex{};   // the 3D view when it is drawn below full resolution
  long frameCount = 0;
  double accum = 0;
  // Poses to draw: the cars moved on by the time the fixed physics steps have not covered
  // yet. Without it a car advances a varying number of steps per frame and shakes at speed.
  std::vector<Vehicle> shown = world.cars;
  NameTags nameTags;

  // Copies a rendered view to the screen as it is. Shadows and smoke leave the texture partly
  // transparent, so with blending on, whatever is behind it would shine through.
  auto drawView = [](const RenderTexture2D &view, Rectangle dst) {
    rlDrawRenderBatchActive();
    rlDisableColorBlend();
    DrawTexturePro(view.texture, Rectangle{0, 0, (float)view.texture.width, (float)-view.texture.height}, dst, Vector2{0, 0}, 0, WHITE);
    rlDrawRenderBatchActive();
    rlEnableColorBlend();
  };

  // Everything in the 3D world, for the main view and the picture-in-picture, except the car
  // `hidden` (-1: none): the one the hood camera sits on.
  auto drawWorld = [&](const Camera3D &cam, bool ortho, bool overlays, const SensorReading *rays, int hidden) {
    // road, verge and grass lie centimetres apart: from high up a further near plane keeps
    // enough depth precision to tell them apart
    rlSetClipPlanes(std::clamp(cam.position.y * 0.1, 0.3, 20.0), 6000.0);
    BeginMode3D(cam);
    rlDisableBackfaceCulling();   // meshes are lit two-sided; winding does not matter
    scene.SetCamera(cam, ortho);
    if (!ortho) scene.DrawSky(cam.position);
    scene.treeLevel = gfx.trees;
    scene.shadows = gfx.shadows == 2;
    scene.trackside = gfx.trackside != 0;
    scene.Draw();
    fx.DrawGround();
    if (overlays && show.trails) trails.Draw();
    if (gfx.shadows > 0)
      for (int i = 0; i < (int)world.cars.size(); i++) if (i != hidden) DrawCarShadow(shown[i]);
    for (int i = 0; i < (int)world.cars.size(); i++) if (i != hidden) models[i].Draw(shown[i]);
    fx.DrawParticles(cam);
    if (rays) DrawRays3D(shown[selected], *rays);
    if (overlays) {
      Vector3 p = To3(shown[selected].Position(), 0.05);
      DrawCircle3D(p, 3.4f, Vector3{1, 0, 0}, 90, Color{255, 230, 80, 255});
      DrawCircle3D(p, 3.5f, Vector3{1, 0, 0}, 90, Color{255, 230, 80, 255});
    }
    rlDrawRenderBatchActive();    // flush immediate-mode geometry (trails, skid marks) while culling is still off
    rlEnableBackfaceCulling();
    EndMode3D();
  };

  while (!WindowShouldClose()) {
    float frame = std::min(GetFrameTime(), 0.05f);
    // ---- keys and gamepad buttons ----
    const bool padBefore = pad.Connected();
    if (pad.Update() && device.Pad() && !aiActive && player >= 0) {
      paused = true;
      say("Gamepad disconnected: P or its Menu button to go on", 1e9);
    }
    else if (pad.Connected() && !padBefore && !paused) say("Gamepad connected (H: buttons)", 4);
    const bool padMenu = menu.open;   // the menu takes A, B and the D-pad while it is open
    if (IsKeyPressed(KEY_C) || pad.Pressed(GAMEPAD_BUTTON_RIGHT_FACE_UP)) rig.Cycle(player >= 0 && selected == player && !aiActive);
    if (IsKeyPressed(KEY_TAB)) selected = (selected + 1) % (int)world.cars.size();
    if (IsKeyPressed(KEY_HOME)) rig.ShowWholeTrack(world.track);
    if (IsKeyPressed(KEY_P) || pad.Pressed(GAMEPAD_BUTTON_MIDDLE_RIGHT)) {
      paused = !paused;
      if (!paused) noticeUntil = 0;
    }
    if (IsKeyPressed(KEY_G) || pad.Pressed(GAMEPAD_BUTTON_MIDDLE_LEFT) ||
        (padMenu && pad.Pressed(GAMEPAD_BUTTON_RIGHT_FACE_RIGHT))) menu.open = !menu.open;
    frameCount++;
    if (IsKeyPressed(KEY_H) || IsKeyPressed(KEY_F1)) help = !help;
    if (IsKeyPressed(KEY_M)) {
      muted = !muted;
      say(!speaker.IsOpen() ? "No sound device" : gfx.sound == 0 ? "Sound is off in the G menu" : muted ? "Sound off" : "Sound on", 1.5);
    }
    bool ctrl = IsKeyDown(KEY_LEFT_CONTROL) || IsKeyDown(KEY_RIGHT_CONTROL);
    if (ctrl && IsKeyPressed(KEY_EQUAL)) { uiManual = std::min(3.0f, Ui::UiScale() * 1.1f); uiAuto = false; }
    if (ctrl && IsKeyPressed(KEY_MINUS)) { uiManual = std::max(0.5f, Ui::UiScale() / 1.1f); uiAuto = false; }
    if (ctrl && IsKeyPressed(KEY_ZERO)) uiAuto = true;
    if (!ctrl && IsKeyPressed(KEY_ZERO)) show.hud = !show.hud;
    // the hood view is the player's own: the AI driver or another car is watched from behind
    if (rig.mode == CamMode::Hood && (player < 0 || selected != player || aiActive)) rig.mode = CamMode::Chase;
    PanelToggles &panels = panelSets[(int)rig.mode];
    if (IsKeyPressed(KEY_ONE)) panels.race = !panels.race;
    if (IsKeyPressed(KEY_TWO)) panels.driver = !panels.driver;
    if (IsKeyPressed(KEY_THREE)) panels.tires = !panels.tires;
    if (IsKeyPressed(KEY_FOUR)) panels.sensors = !panels.sensors;
    if (IsKeyPressed(KEY_FIVE) || pad.Pressed(GAMEPAD_BUTTON_RIGHT_FACE_LEFT)) panels.pip = !panels.pip;
    if (IsKeyPressed(KEY_SIX)) show.trails = !show.trails;
    if (IsKeyPressed(KEY_SEVEN)) show.rays = !show.rays;
    if (IsKeyPressed(KEY_R) || (!padMenu && pad.Pressed(GAMEPAD_BUTTON_RIGHT_FACE_RIGHT))) {
      world.Respawn(player >= 0 ? player : selected);
      keyboard.Reset();
      rig.Snap();
      pipRig.Snap();
      if (aiActive && player >= 0) {
        aiPedals.Reset();
        aiSubstep = 0;
        aiPrevSteer = 0.0;
        aiPrevPedal = 0.0;
        stepAiDecision();
      }
    }
    if (player >= 0) {
      // A pans the god and top views, so only I works there
      bool aiKey = IsKeyPressed(KEY_I) || (rig.AtCar() && IsKeyPressed(KEY_A)) ||
                   (!padMenu && pad.Pressed(GAMEPAD_BUTTON_RIGHT_FACE_DOWN));
      if (aiAgent && aiKey) setAiActive(!aiActive);
      Vehicle &pc = world.cars[player];
      // the shoulder buttons are easily touched, so they leave the AI driver's car alone
      const bool tcs = IsKeyPressed(KEY_T) || (!aiActive && pad.Pressed(GAMEPAD_BUTTON_RIGHT_TRIGGER_1));
      const bool abs = IsKeyPressed(KEY_B) || (!aiActive && pad.Pressed(GAMEPAD_BUTTON_LEFT_TRIGGER_1));
      if (tcs) pc.tcsAssist = !pc.tcsAssist;
      if (abs) pc.absAssist = !pc.absAssist;
      if (tcs) say(pc.tcsAssist ? "Traction control on" : "Traction control off", 1.5);
      if (abs) say(pc.absAssist ? "ABS on" : "ABS off", 1.5);
      if (IsKeyPressed(KEY_LEFT_BRACKET)) pc.spec.cgToFront = std::min(pc.spec.cgToFront + 0.05, pc.spec.wheelbase - 0.6);
      if (IsKeyPressed(KEY_RIGHT_BRACKET)) pc.spec.cgToFront = std::max(pc.spec.cgToFront - 0.05, 0.6);
      if (!ctrl && IsKeyPressed(KEY_MINUS)) pc.spec.cgHeight = std::max(pc.spec.cgHeight - 0.05, 0.25);
      if (!ctrl && IsKeyPressed(KEY_EQUAL)) pc.spec.cgHeight = std::min(pc.spec.cgHeight + 0.05, 1.0);
      pc.UpdateGeometry();
    }
    if (!menu.open && (rig.mode == CamMode::God || rig.mode == CamMode::Top) && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
      Vec2 g;
      if (rig.MouseGround(g)) {
        double best = 8.0;
        for (size_t i = 0; i < world.cars.size(); i++) {
          double d = (world.cars[i].Position() - g).Length();
          if (d < best) { best = d; selected = (int)i; }
        }
      }
    }

    // ---- drivers ----
    for (size_t i = 0; i < bots.size(); i++) controls[i] = bots[i].Drive(world, (int)i);
    if (player >= 0 && !opt.shot.empty()) {
      controls[player] = BotDriver().Drive(world, player);   // screenshot runs: a bot drives the player car
    }
    else if (player >= 0 && !aiActive) {
      KeyboardState k;
      k.left = IsKeyDown(KEY_LEFT);
      k.right = IsKeyDown(KEY_RIGHT);
      k.throttle = IsKeyDown(KEY_UP);
      k.brake = IsKeyDown(KEY_DOWN);
      k.fine = IsKeyDown(KEY_LEFT_SHIFT) || IsKeyDown(KEY_RIGHT_SHIFT);
      if (device.Update(k.left || k.right || k.throttle || k.brake, pad.Driving())) keyboard.Reset();
      const Vehicle &pc = world.cars[player];
      Controls c = device.Pad() ? GamepadControls(pad.stickX, pad.rightTrigger, pad.leftTrigger, pc)
                                : keyboard.Update(k, frame, pc.Speed());
      controls[player] = c;
    }

    // ---- simulate ----
    double jolt = 0;   // collisions of the player's car in this frame (N s)
    impacts.clear();
    if (!paused && !(menu.open && opt.shot.empty())) {   // the arrow keys are the menu's while it is open
      accum += frame;
      while (accum >= kPhysicsDt) {
        if (player >= 0 && aiActive) {
          if (aiSubstep == 0) stepAiDecision();
          controls[player] = aiPedals.Update(aiTarget, kPhysicsDt);
        }
        world.Step(controls);
        if (player >= 0 && aiActive) {
          aiStepWall += world.status[player].wallImpulse;
          aiSubstep++;
          if (aiSubstep >= aiSpec.substeps) {
            double dp = world.status[player].progress - aiStepStartProgress;
            double pedal = aiTarget.brake > 0.01 ? -aiTarget.brake : aiTarget.throttle;
            aiInfo.reward = ComputeStepRewardTerms(world.cars[player], world.status[player], world.track,
                                                   aiRewardCfg, dp, aiStepWall, aiTarget.steer,
                                                   aiTarget.steer - aiPrevSteer, pedal - aiPrevPedal);
            aiPrevSteer = aiTarget.steer;
            aiPrevPedal = pedal;
            aiSubstep = 0;
          }
        }
        accum -= kPhysicsDt;
      }
      // bots that are stuck or facing the wrong way go back on the track
      for (size_t i = 0; i < bots.size(); i++) {
        bool slow = world.cars[i].Speed() < 1.0;
        stuck[i] = slow || world.status[i].wrongWayTime > 0 ? stuck[i] + frame : 0;
        if (stuck[i] > 3.0) { world.Respawn((int)i); stuck[i] = 0; }
      }
      for (const ImpactEvent &e : world.events)
        if (player >= 0 && (e.car == player || e.other == player)) jolt += e.impulse;
      impacts = world.events;
      fx.Update(world, frame);   // clears the events
      trails.Update(world);
      telemetry.Record(world, selected);
    }
    shown = world.cars;
    for (Vehicle &c : shown) c.SetPose(c.Position() + c.Velocity() * accum, c.Yaw() + c.YawRate() * accum);
    const AiInfo &panelAi = (selected == player && aiActive) ? aiInfo : noAi;
    const SensorConfig &panelSensorCfg = (selected == player && aiActive) ? aiSensorCfg : sensorCfg;
    SensorReading sensors = ReadSensors(world, selected, panelSensorCfg);

    // UI scale: fit the 1440 x 900 layout to the window (or the Ctrl +/- choice)
    float ui = uiAuto ? std::clamp(std::min(GetScreenWidth() / 1440.0f, GetScreenHeight() / 900.0f), 0.6f, 3.0f)
                      : uiManual;
    Ui::SetUiScale(ui);
    int sw = (int)(GetScreenWidth() / ui), sh = (int)(GetScreenHeight() / ui);   // logical size
    const PanelLayout layout = LayoutPanels(panels, show.hud, (float)sw, (float)sh, (int)world.cars.size(),
                                            SensorPanelHeight(panelAi));
    rig.SetFreeArea(layout.free, (float)sw, (float)sh);
    rig.Update(shown, selected, frame, !menu.open, pad.camera);
    const Rectangle menuBox = GraphicsMenu::Place((float)sw, (float)sh);
    Vector2 mouse = GetMousePosition();
    const int padX = pad.Pressed(GAMEPAD_BUTTON_LEFT_FACE_RIGHT) - pad.Pressed(GAMEPAD_BUTTON_LEFT_FACE_LEFT);
    const int padY = pad.Pressed(GAMEPAD_BUTTON_LEFT_FACE_DOWN) - pad.Pressed(GAMEPAD_BUTTON_LEFT_FACE_UP);
    const int vibrationBefore = gfx.vibration, soundBefore = gfx.sound;
    if (menu.Update(gfx, menuBox, Vector2{mouse.x / ui, mouse.y / ui}, padX, padY) && !SaveGraphics(gfx))
      TraceLog(LOG_WARNING, "could not save %s", GraphicsFile());
    if (gfx.vibration != vibrationBefore) rumble.Hit(0.8);   // feel the new setting
    if (player >= 0) {
      const bool driving = device.Pad() && !aiActive && !paused && !menu.open && IsWindowFocused() && opt.shot.empty();
      RumbleOutput out = rumble.Update(world.cars[player], world.status[player], jolt, driving, frame);
      out.low *= gfx.Vibration();
      out.high *= gfx.Vibration();
      motors.Set(pad.Connected() ? out : RumbleOutput(), GetTime());
    }
    if (speaker.IsOpen()) {
      const bool playing = !paused && !menu.open && IsWindowFocused();
      const SoundFrame sound = director.Update(world, selected, ListenFrom(rig, world.cars[selected]), impacts, playing, frame);
      if (gfx.sound != soundBefore) {   // the race is silent behind the menu: let the new loudness be heard
        muted = false;
        director.hits.push_back(HitSound{0.5f, false, 1, 0});
      }
      speaker.synth.Send(sound, director.hits, muted ? 0 : gfx.Volume());
    }
    int pipW = (int)std::lround(400 * ui), pipH = (int)std::lround(225 * ui);
    bool drawPip = gfx.picture == 1 || frameCount % 2 == 0;
    if (pipTex.texture.width != pipW || pipTex.texture.height != pipH) {
      drawPip = true;
      if (pipTex.id) UnloadRenderTexture(pipTex);
      pipTex = LoadRenderTexture(pipW, pipH);
    }

    // picture-in-picture: chase view of the selected car, or a close top view in chase mode
    bool pip = show.hud && panels.pip;
    if (pip) {
      CamMode pipMode = rig.AtCar() ? CamMode::Top : CamMode::Chase;
      drawPip = drawPip || pipMode != pipRig.mode;
      pipRig.mode = pipMode;
      pipRig.Update(shown, selected, frame, false);
    }
    if (pip && drawPip) {
      BeginTextureMode(pipTex);
      ClearBackground(scene.horizon);
      drawWorld(pipRig.cam, pipRig.mode == CamMode::Top, pipRig.mode == CamMode::Top, nullptr, -1);
      EndTextureMode();
    }

    // ---- draw ----
    std::vector<int> order = world.Standings();
    std::vector<int> place(world.cars.size());
    for (size_t k = 0; k < order.size(); k++) place[order[k]] = (int)k + 1;

    auto drawMain = [&] {
      ClearBackground(scene.horizon);
      drawWorld(rig.cam, rig.mode == CamMode::Top, !rig.AtCar(), show.rays ? &sensors : nullptr,
                rig.mode == CamMode::Hood ? selected : -1);
    };
    const bool reduced = gfx.Scale() < 1;
    if (reduced) {   // draw small, then stretch over the window; the panels stay sharp
      int w = std::max(1, (int)(GetScreenWidth() * gfx.Scale())), h = std::max(1, (int)(GetScreenHeight() * gfx.Scale()));
      if (sceneTex.texture.width != w || sceneTex.texture.height != h) {
        if (sceneTex.id) UnloadRenderTexture(sceneTex);
        sceneTex = LoadRenderTexture(w, h);
        SetTextureFilter(sceneTex.texture, TEXTURE_FILTER_BILINEAR);
      }
      BeginTextureMode(sceneTex);
      drawMain();
      EndTextureMode();
    }

    BeginDrawing();
    if (reduced) drawView(sceneTex, Rectangle{0, 0, (float)GetScreenWidth(), (float)GetScreenHeight()});
    else drawMain();
    Camera2D hudCam{};
    hudCam.zoom = ui;
    BeginMode2D(hudCam);

    nameTags.Draw(shown, names, place, selected, rig.AtCar() ? selected : -1, rig.cam, ui, frame);

    if (show.hud) {
      if (panels.race) DrawRacePanel(layout.race, world, selected, names[selected], place[selected], minimap, colors);
      DrawStandings(layout.standings, world, selected, names, colors);
      if (pip) {
        Rectangle dst = layout.pip;
        DrawRectangle((int)dst.x - 3, (int)dst.y - 3, (int)dst.width + 6, (int)dst.height + 6, Color{12, 16, 22, 200});
        drawView(pipTex, dst);
        Ui::DrawT(TextFormat("%s  %s", names[selected].c_str(), CamModeName(pipRig.mode)), (int)dst.x + 6,
                 (int)(dst.y + dst.height - 18), 14, RAYWHITE);
      }
      if (panels.sensors) DrawSensorPanel(layout.sensors, sensors, panelSensorCfg, panelAi);
      if (panels.driver) DrawDriverPanel(layout.driver, world.cars[selected], telemetry, false);
      if (panels.tires) DrawTirePanel(layout.tires, world.cars[selected], world.status[selected], telemetry);
    }
    menu.Draw(gfx, menuBox);
    if (paused) Ui::DrawT("PAUSED", sw / 2 - 60, 20, 30, RED);
    if (GetTime() < noticeUntil) {   // in the part of the window without panels
      const float w = (float)Ui::Measure(notice.c_str(), 20);
      const float x = layout.free.x + (layout.free.width - w) / 2, y = std::max(layout.free.y + 14, 60.0f);
      DrawRectangleRounded(Rectangle{x - 14, y - 6, w + 28, 34}, 0.4f, 6, Color{12, 16, 22, 200});
      Ui::DrawT(notice.c_str(), x, y, 20, Color{255, 210, 60, 255});
    }
    if (help && !menu.open) {
      const char *lines[] = {
        "DRIVE    arrows (hold Down at a stop to reverse)   Shift fine control   R back on track",
        "         I AI driver (or A in chase view)   T traction control   B ABS   [ ] CG back/fwd   - = CG height",
        "CAMERA   C chase / hood (when you drive) / top / god   Tab or click: select car   Z follow car   Home whole track",
        "         god/top: wheel zoom, WASD / middle-drag pan   god: right-drag orbit, X all cars",
        "PANELS   0 all   1 race   2 driver   3 tires   4 AI view   5 picture   (1-5 kept per view)",
        "         6 speed trails   7 sensor rays in 3D        P pause   H help",
        "GRAPHICS G menu: trees, shadows, resolution ... (what costs FPS), sound, vibration   M mute",
        "UI SIZE  Ctrl + =  larger   Ctrl + -  smaller   Ctrl + 0  fit to window",
        "GAMEPAD  left stick steer   RT throttle   LT brake (hold at a stop to reverse)   right stick camera",
        "         A AI driver   B back on track   X picture   Y camera view   LB ABS   RB traction control",
        "         Menu pause   View graphics menu (D-pad to choose, B to close)",
      };
      int n = (int)(sizeof lines / sizeof *lines), bw = 860, bh = 28 * n + 50;
      Rectangle r{(float)(sw - bw) / 2, (float)(sh - bh) / 2, (float)bw, (float)bh};
      Ui::Box(r, "KEYS");
      for (int k = 0; k < n; k++) Ui::DrawT(lines[k], (int)r.x + 20, (int)r.y + 36 + 28 * k, 18, RAYWHITE);
    }
    else {
      const char *hint = "H: keys   G: graphics, sound";
      const float x = (float)(sw / 2 + 40 - Ui::Measure(hint, 16));
      DrawRectangleRounded(Rectangle{x - 10, sh - 25.0f, sw / 2 + 232 - x, 24}, 0.4f, 6, Color{12, 16, 22, 110});   // over a white hood
      Ui::DrawT(hint, x, sh - 22.0f, 16, Color{255, 255, 255, 180});
    }
    Ui::DrawT(TextFormat("%d FPS   UI %.0f%%", GetFPS(), ui * 100), sw / 2 + 60, sh - 22, 16, Color{120, 220, 120, 200});
    EndMode2D();
    EndDrawing();
    if (!opt.shot.empty() && world.time >= opt.shotTime) {
      TakeScreenshot(opt.shot.c_str());
      break;
    }
  }

  speaker.Close();
  Ui::UnloadUiFonts();
  if (pipTex.id) UnloadRenderTexture(pipTex);
  if (sceneTex.id) UnloadRenderTexture(sceneTex);
  fx.Unload();
  for (CarModel &m : models) m.Unload();
  scene.Unload();
  CloseWindow();
  return 0;
}

int main(int argc, char **argv)
{
  GuiOptions opt;
  TrainOptions train;
  int mode = 0;          // 0 GUI, 1 train, 2 eval, 3 eval bot, 4 imitate the bot
  long count = 0;
  int laps = 2;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--check") == 0) return RunChecks();
    else if (strcmp(argv[i], "--train") == 0 && i + 1 < argc) { mode = 1; train.steps = atol(argv[++i]); }
    else if (strcmp(argv[i], "--eval") == 0 && i + 1 < argc) { mode = 2; count = atol(argv[++i]); }
    else if (strcmp(argv[i], "--eval-bot") == 0 && i + 1 < argc) { mode = 3; count = atol(argv[++i]); }
    else if (strcmp(argv[i], "--dagger") == 0 && i + 1 < argc) { mode = 4; count = atol(argv[++i]); }
    else if (strcmp(argv[i], "--dagger-steps") == 0 && i + 1 < argc) train.daggerSteps = std::max(100L, atol(argv[++i]));
    else if (strcmp(argv[i], "--bot-skill") == 0 && i + 1 < argc) train.botSkill = atof(argv[++i]);
    else if (strcmp(argv[i], "--teacher") == 0 && i + 1 < argc) train.teacher = argv[++i];
    else if (strcmp(argv[i], "--corner-teacher") == 0 && i + 1 < argc) train.cornerTeacher = argv[++i];
    else if (strcmp(argv[i], "--safety") == 0 && i + 1 < argc) train.safety = atof(argv[++i]);
    else if (strcmp(argv[i], "--safety-noise") == 0 && i + 1 < argc) train.safetyNoise = atof(argv[++i]);
    else if (strcmp(argv[i], "--safety-lateral") == 0 && i + 1 < argc) train.safetyLateral = atof(argv[++i]);
    else if (strcmp(argv[i], "--corner-look") == 0 && i + 1 < argc) train.cornerLook = atof(argv[++i]);
    else if ((strcmp(argv[i], "--sensors") == 0 || strcmp(argv[i], "--rate") == 0 || strcmp(argv[i], "--steer") == 0) && i + 1 < argc) {
      const char *key = argv[i] + 2, *value = argv[++i];
      if (!DriverSpec().Set(key, value)) {
        fprintf(stderr, "--%s %s: expected --sensors map|onboard, --rate 20|40|..., --steer linear|fine\n", key, value);
        return 1;
      }
      train.driver.push_back({key, value});
    }
    else if (strcmp(argv[i], "--train-every") == 0 && i + 1 < argc) train.trainEvery = std::max(1, atoi(argv[++i]));
    else if (strcmp(argv[i], "--laps") == 0 && i + 1 < argc) laps = atoi(argv[++i]);
    else if (strcmp(argv[i], "--stage") == 0 && i + 1 < argc) train.stage = atoi(argv[++i]);
    else if (strcmp(argv[i], "--resume") == 0) train.resume = true;
    else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) train.seed = atol(argv[++i]);
    else if (strcmp(argv[i], "--hidden") == 0 && i + 1 < argc) train.hidden = atoi(argv[++i]);
    else if (strcmp(argv[i], "--noise") == 0 && i + 1 < argc) train.noise = atof(argv[++i]);
    else if (strcmp(argv[i], "--demo") == 0 && i + 1 < argc) train.demoSteps = atol(argv[++i]);
    else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) train.model = argv[++i];
    else if (strcmp(argv[i], "--from") == 0 && i + 1 < argc) train.from = argv[++i];
    else if (strcmp(argv[i], "--critic-warmup") == 0 && i + 1 < argc) train.criticWarmup = atol(argv[++i]);
    else if (strcmp(argv[i], "--oval-share") == 0 && i + 1 < argc) train.ovalShare = atof(argv[++i]);
    else if (strcmp(argv[i], "--hard-starts") == 0 && i + 1 < argc) train.hardStarts = atof(argv[++i]);
    else if (strcmp(argv[i], "--fast-corners") == 0 && i + 1 < argc) train.fastCorners = atof(argv[++i]);
    else if (strcmp(argv[i], "--track-pool") == 0 && i + 1 < argc) train.trackPool = std::max(1, atoi(argv[++i]));
    else if (strcmp(argv[i], "--eval-seed") == 0 && i + 1 < argc) train.evalSeed = std::max(1001L, atol(argv[++i]));
    else if (strcmp(argv[i], "--mid-drift-starts") == 0 && i + 1 < argc) train.midDriftStarts = atof(argv[++i]);
    else if (strcmp(argv[i], "--hairpin-share") == 0 && i + 1 < argc) train.hairpinShare = atof(argv[++i]);
    else if (strcmp(argv[i], "--episode-time") == 0 && i + 1 < argc) train.episodeTime = atof(argv[++i]);
    else if (strcmp(argv[i], "--start-speed") == 0 && i + 1 < argc) train.startSpeed = atof(argv[++i]);
    else if (strcmp(argv[i], "--anchor") == 0 && i + 1 < argc) train.anchor = atof(argv[++i]);
    else if (strcmp(argv[i], "--anchor-end") == 0 && i + 1 < argc) train.anchorEnd = atof(argv[++i]);
    else if (strcmp(argv[i], "--corner-anchor") == 0 && i + 1 < argc) train.cornerAnchor = atof(argv[++i]);
    else if (strcmp(argv[i], "--corner-noise") == 0 && i + 1 < argc) train.cornerNoise = atof(argv[++i]);
    else if (strcmp(argv[i], "--drift-demo") == 0 && i + 1 < argc) train.driftDemo = argv[++i];
    else if (strcmp(argv[i], "--drift-demo-steps") == 0 && i + 1 < argc) train.driftDemoSteps = atol(argv[++i]);
    else if (strcmp(argv[i], "--drift-bc-epochs") == 0 && i + 1 < argc) train.driftBcEpochs = atoi(argv[++i]);
    else if (strcmp(argv[i], "--actor-lr") == 0 && i + 1 < argc) train.actorLr = atof(argv[++i]);
    else if (strcmp(argv[i], "--target-noise") == 0 && i + 1 < argc) train.targetNoise = atof(argv[++i]);
    else if (strcmp(argv[i], "--eval-tracks") == 0 && i + 1 < argc) train.evalCount = std::max(1, atoi(argv[++i]));
    else if (strcmp(argv[i], "--drift-scale") == 0 && i + 1 < argc) train.driftScale = atof(argv[++i]);
    else if (strcmp(argv[i], "--drift-min-speed") == 0 && i + 1 < argc) train.driftMinSpeed = atof(argv[++i]);
    else if (strcmp(argv[i], "--drift-curvature") == 0 && i + 1 < argc) train.driftMinCurvature = atof(argv[++i]);
    else if (strcmp(argv[i], "--straight-steer") == 0 && i + 1 < argc) train.straightSteer = atof(argv[++i]);
    else if (strcmp(argv[i], "--straight-yaw") == 0 && i + 1 < argc) train.straightYaw = atof(argv[++i]);
    else if (strcmp(argv[i], "--time-penalty") == 0 && i + 1 < argc) train.timePenalty = atof(argv[++i]);
    else if (strcmp(argv[i], "--crash-impulse") == 0 && i + 1 < argc) train.crashImpulse = atof(argv[++i]);
    else if (strcmp(argv[i], "--crash-penalty") == 0 && i + 1 < argc) train.crashPenalty = atof(argv[++i]);
    else if (strcmp(argv[i], "--smooth") == 0 && i + 1 < argc) train.smooth = atof(argv[++i]);
    else if (strcmp(argv[i], "--saturation") == 0 && i + 1 < argc) train.saturation = atof(argv[++i]);
    else if (strcmp(argv[i], "--track") == 0 && i + 1 < argc) {
      const char *t = argv[++i];
      opt.oval = strcmp(t, "oval") == 0 ? 1 : strcmp(t, "oval-cw") == 0 ? -1 : 0;
      if (!opt.oval) opt.trackSeed = atol(t);
    }
    else if (strcmp(argv[i], "--bots") == 0 && i + 1 < argc) opt.bots = atoi(argv[++i]);
    else if (strcmp(argv[i], "--spectate") == 0) opt.spectate = true;
    else if (strcmp(argv[i], "--ai") == 0) opt.startAi = true;
    else if (strcmp(argv[i], "--menu") == 0) opt.menu = true;
    else if (strcmp(argv[i], "--graphics") == 0 && i + 1 < argc) {
      std::string level = argv[++i];
      opt.graphics = level == "low" ? 0 : (level == "medium" ? 1 : 2);
    }
    else if (strcmp(argv[i], "--shot") == 0 && i + 1 < argc) opt.shot = argv[++i];
    else if (strcmp(argv[i], "--sound-demo") == 0 && i + 1 < argc) return WriteSoundDemo(argv[++i]);
    else if (strcmp(argv[i], "--cam") == 0 && i + 1 < argc) opt.shotCam = atoi(argv[++i]);
    else if (strcmp(argv[i], "--shot-time") == 0 && i + 1 < argc) opt.shotTime = atof(argv[++i]);
  }
  opt.model = train.model;
  opt.hidden = train.hidden;
  opt.reward = train;
  if (mode == 1) return TrainRacer(train);
  if (mode == 2) return EvalRacer(train, (int)std::max(1L, count), laps);
  if (mode == 3) { EvalBot((int)std::max(1L, count), laps); return 0; }
  if (mode == 4) return TrainDagger(train, (int)std::max(1L, count));
  return RunGui(opt);
}
