#ifndef __RACER_AUDIO_H__
#define __RACER_AUDIO_H__

// The car's sounds, synthesised: no sound files and no raylib in here (speaker.h plays them).
//
//   SoundDirector   game thread, once per frame: what can be heard from where the camera is
//                   (engines, tires, surfaces, wind) and which contacts are a hit or a scrape
//   Synth           audio thread: turns that into samples
//
// The engine is a straight six: six exhaust pulses per two turns of the crank, each a little
// different, through a few pipe resonances. Everything else is filtered noise, apart from the
// squeal of the tires and the ringing of the metal.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>
#include "world.h"

namespace Racer
{
  constexpr int kSampleRate = 48000;
  constexpr int kSoundCars = 16;   // cars beyond this one are silent

  // ------------------------------------------------------------------ what to play

  struct CarSound
  {
    float rpm = 900, load = 0;      // load: 0 closed throttle .. 1 full
    float pitch = 1;                // Doppler factor
    float gain = 0, pan = 0;        // pan: -1 left .. 1 right
    float squealFront = 0, squealRear = 0;   // 0..1
    bool limiter = false;           // fuel cut at the redline
  };

  struct SoundFrame
  {
    CarSound cars[kSoundCars];
    float grass = 0, curb = 0, speed = 0;     // the car we listen from; speed in m/s
    float near = 0;                           // how much of its wind and road noise is heard
    float scrape = 0, scrapePan = 0, scrapeSpeed = 0;
    float master = 0;                         // 0 while paused; hits that have begun ring out
  };

  struct HitSound
  {
    float strength = 0;   // 0..1
    bool metal = false;   // car against car
    float gain = 1, pan = 0;
  };

  struct Listener
  {
    Vec2 position, velocity;
    Vec2 right = Vec2(0, -1);    // unit vector towards the right of the picture
    bool atCar = true;           // chase or hood view: close to the selected car
    double level = 1;            // loudness of the selected car in this view
  };

  // ------------------------------------------------------------------ SoundDirector

  class SoundDirector
  {
  public:
    // Hits found by the last Update().
    std::vector<HitSound> hits;

    // `events`: collisions since the last call. `playing` false: paused, everything fades out.
    SoundFrame Update(const World &world, int selected, const Listener &ear,
                      const std::vector<ImpactEvent> &events, bool playing, double dt)
    {
      SoundFrame f;
      hits.clear();
      m_time += dt;
      m_launch.resize(world.cars.size(), 0);
      f.master = playing ? 1 : 0;
      for (int i = 0; i < std::min((int)world.cars.size(), kSoundCars); i++) f.cars[i] = Car(world, i, selected, ear);
      const Vehicle &car = world.cars[selected];
      f.speed = (float)car.Speed();
      f.near = (float)(ear.atCar ? ear.level : 0.35 * ear.level);
      for (const Surface s : world.status[selected].wheelSurface) {
        f.grass += s == Surface::Grass ? 0.25f : 0;
        f.curb += s == Surface::Curb ? 0.25f : 0;
      }
      if (playing) Contacts(world, ear, selected, events, f);
      return f;
    }

    // Loudness and side of a sound at `p`.
    static void Place(const Vec2 &p, const Listener &ear, float &gain, float &pan)
    {
      const Vec2 to = p - ear.position;
      const double d = to.Length(), close = ear.atCar ? 9 : 35;   // metres at half the loudness
      gain = (float)(ear.level * close / (close + d) * Clamp((350 - d) / 100, 0, 1));
      pan = (float)(0.8 * Dot(to, ear.right) / (d + 0.5 * close));
    }

  private:
    struct Contact { int a, b; double last, level; };   // two cars, or a car and a wall (b = -1)
    std::vector<Contact> m_contacts;
    std::vector<char> m_launch;   // pulling away: the clutch still slips
    double m_time = 0;

    CarSound Car(const World &world, int i, int selected, const Listener &ear)
    {
      const Vehicle &car = world.cars[i];
      const EngineSpec &e = car.spec.engine;
      CarSound s;
      const double throttle = car.Applied().throttle;
      // The model closes the clutch at 1200 rpm, where its rpm drops from the launch rpm in
      // one step. The ear expects the clutch to slip until the car has caught up.
      double rpm = car.Rpm();
      const double slipping = e.idleRpm + throttle * (e.launchRpm - e.idleRpm);
      if (!car.ClutchClosed() && !car.Shifting()) m_launch[i] = 1;
      else if (rpm >= slipping || std::abs(car.Gear()) > 1) m_launch[i] = 0;
      if (m_launch[i]) rpm = 0.78 * slipping + 0.22 * (car.ClutchClosed() ? rpm : e.idleRpm);   // rises a little meanwhile
      s.rpm = (float)rpm;
      s.load = car.Shifting() ? 0 : (float)(throttle * car.TcsCut());
      s.limiter = rpm > e.redlineRpm - 20;

      if (i == selected && ear.atCar) s.gain = (float)ear.level;
      else {
        Place(car.Position(), ear, s.gain, s.pan);
        const Vec2 to = car.Position() - ear.position;
        const double d = to.Length();
        if (ear.atCar && d > 1) {   // not between the car and a camera high above it
          const Vec2 n = to * (1 / d);
          s.pitch = (float)Clamp((343 + Dot(ear.velocity, n)) / (343 + Dot(car.Velocity(), n)), 0.7, 1.4);
        }
      }

      // tires: from just before the peak of the grip curve, weighted by the load they carry
      const double speed = car.Speed();
      for (int k = 0; k < 4; k++) {
        const Wheel &w = car.GetWheel(k);
        if (world.status[i].wheelSurface[k] == Surface::Grass) continue;
        const double pace = std::max(speed, std::fabs(w.omega) * car.spec.wheelRadius);
        const double amount = Clamp((w.tire.slip - 0.95) / 2, 0, 1) * Clamp((pace - 3) / 6, 0, 1) *
                              Clamp(w.load / (0.4 * car.spec.mass * kGravity), 0, 1);
        (k < 2 ? s.squealFront : s.squealRear) += (float)amount;
      }
      s.squealFront = std::min(1.0f, s.squealFront);
      s.squealRear = std::min(1.0f, s.squealRear);
      return s;
    }

    // A car that rubs along a wall reports a collision in every physics step: only the first
    // one, or one much harder than those before, is a hit; the others make the scraping noise.
    void Contacts(const World &world, const Listener &ear, int selected, const std::vector<ImpactEvent> &events, SoundFrame &f)
    {
      struct Sum { int a, b; double impulse; Vec2 point; };
      std::vector<Sum> sums;
      for (const ImpactEvent &e : events) {
        auto it = std::find_if(sums.begin(), sums.end(), [&](const Sum &s) { return s.a == e.car && s.b == e.other; });
        if (it == sums.end()) sums.push_back({e.car, e.other, e.impulse, e.point});
        else it->impulse += e.impulse;
      }
      for (const Sum &s : sums) {
        auto it = std::find_if(m_contacts.begin(), m_contacts.end(), [&](const Contact &c) { return c.a == s.a && c.b == s.b; });
        if (it == m_contacts.end()) it = m_contacts.insert(m_contacts.end(), Contact{s.a, s.b, -1e9, 0});
        const bool fresh = m_time - it->last > 0.2;
        it->level *= std::exp(-(m_time - it->last) / 0.2);
        float gain, pan;
        Place(s.point, ear, gain, pan);
        if (ear.atCar && (s.a == selected || s.b == selected)) gain = (float)ear.level;
        if (s.impulse > (fresh ? 120 : 4 * it->level + 400))
          hits.push_back({(float)std::min(1.0, std::sqrt(s.impulse / 20000)), s.b >= 0, gain, pan});
        if (!fresh) {
          const Vec2 v = world.cars[s.a].Velocity() - (s.b >= 0 ? world.cars[s.b].Velocity() : Vec2());
          const float amount = gain * (float)(Clamp(v.Length() / 15, 0, 1) * Clamp(0.3 + s.impulse / 1500, 0, 1));
          if (amount > f.scrape) {
            f.scrape = amount;
            f.scrapePan = pan;
            f.scrapeSpeed = (float)v.Length();
          }
        }
        it->last = m_time;
        it->level = std::max(it->level, s.impulse);
      }
      m_contacts.erase(std::remove_if(m_contacts.begin(), m_contacts.end(),
                                      [&](const Contact &c) { return m_time - c.last > 1; }), m_contacts.end());
    }
  };

  // ------------------------------------------------------------------ Synth

  namespace Dsp
  {
    constexpr float kTau = 6.2831853f;

    struct Noise
    {
      uint32_t state = 22222;
      float operator()()   // -1..1
      {
        state = state * 1664525u + 1013904223u;
        return (float)(int32_t)state * (1.0f / 2147483648.0f);
      }
    };

    // Weight of the new value per sample for a time constant in seconds.
    inline float Rate(double tau) { return (float)(1 - std::exp(-1 / (tau * kSampleRate))); }

    // Value that eases towards a target.
    struct Smooth
    {
      float v = 0;
      float To(float target, float rate) { return v += (target - v) * rate; }
    };

    // State variable filter: low, band and high pass at once, safe to retune while it runs.
    struct Filter
    {
      float g = 0.1f, k = 1, a1 = 0, s1 = 0, s2 = 0, low = 0, band = 0, high = 0;
      void Tune(float hz, float q)
      {
        g = std::tan(3.1415927f * std::clamp(hz, 10.0f, 0.45f * kSampleRate) / kSampleRate);
        k = 1 / q;
        a1 = 1 / (1 + g * (g + k));
      }
      void Run(float x)
      {
        x += 1e-15f;   // keeps the states off the very slow denormal numbers
        high = (x - (g + k) * s1 - s2) * a1;
        band = g * high + s1;
        s1 = g * high + band;
        low = g * band + s2;
        s2 = g * band + low;
        band *= k;     // peak gain 1
      }
    };

    inline float Sine(float turns) { return std::sin(kTau * turns); }
    inline float Wrap(float turns) { return turns - std::floor(turns); }
    inline float SoftClip(float x) { return x / std::sqrt(1 + x * x); }   // never reaches 1
  }

  class Synth
  {
  public:
    // Game thread.
    void Send(const SoundFrame &frame, const std::vector<HitSound> &hits, float volume)
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      m_next = frame;
      m_volume = volume;
      for (const HitSound &h : hits) if (m_waiting.size() < 8) m_waiting.push_back(h);
    }

    // Audio thread: `frames` pairs of left and right samples within -1..1.
    void Render(float *out, int frames)
    {
      if (m_mutex.try_lock()) {   // the game is writing just now: go on with the old values
        m_now = m_next;
        m_nowVolume = m_volume;
        m_start.swap(m_waiting);
        m_waiting.clear();
        m_mutex.unlock();
        for (const HitSound &h : m_start) StartHit(h);
        m_start.clear();
      }
      for (int done = 0; done < frames; done += kBlock) Block(out + 2 * done, std::min(kBlock, frames - done));
    }

  private:
    static constexpr int kBlock = 64;   // samples between filter updates
    static constexpr int kModes = 6;

    struct Engine
    {
      Dsp::Smooth rpm{900}, load, left, right, front, rear;
      float phase = 0, pulse = 1, before = 1;   // time since the last pulse (0..1) and their strengths
      int cylinder = 0;
      float cut = 0;               // the redline's on and off
      float squeal[2] = {0, 0.4f}, drift[2] = {0, 0}, rough[2] = {0, 0};
      Dsp::Filter dc, boom, throat, rasp, tone, air, scrub;
    };
    struct Hit
    {
      bool on = false, metal = false;
      float strength = 0, left = 0, right = 0, t = 0, thud = 0;
      float ring[kModes] = {}, step[kModes] = {}, amp[kModes] = {}, fade[kModes] = {};
      float crunch = 0;
      Dsp::Filter dull, bright;
    };

    std::mutex m_mutex;
    SoundFrame m_next, m_now;
    float m_volume = 1, m_nowVolume = 1;
    std::vector<HitSound> m_waiting, m_start;

    Dsp::Noise m_noise;
    Engine m_engines[kSoundCars];
    Hit m_hits[6];
    Dsp::Smooth m_master, m_level, m_grass, m_curb, m_speed, m_near, m_scrape, m_scrapePan;
    Dsp::Filter m_wind, m_road, m_dirt, m_ribs, m_steel, m_grind;
    float m_rib = 0, m_bump = 0, m_gust = 0, m_chatter = 0;

    void Block(float *out, int n)
    {
      static const float r5 = Dsp::Rate(0.005), r20 = Dsp::Rate(0.02), r40 = Dsp::Rate(0.04), r80 = Dsp::Rate(0.08);
      float left[kBlock] = {}, right[kBlock] = {};
      for (int i = 0; i < kSoundCars; i++) RunEngine(m_engines[i], m_now.cars[i], left, right, n);

      const float speed = m_speed.v;
      m_wind.Tune(250 + 14 * speed, 0.6f);
      m_road.Tune(110 + 3 * speed, 0.8f);
      m_dirt.Tune(260 + 4 * speed, 0.9f);
      m_ribs.Tune(170, 1.5f);
      m_steel.Tune(1500 + 18 * m_now.scrapeSpeed, 4);
      m_grind.Tune(520 + 6 * m_now.scrapeSpeed, 1.2f);
      for (int i = 0; i < n; i++) {
        const float v = m_speed.To(m_now.speed, r80), near = m_near.To(m_now.near, r40);
        const float grass = m_grass.To(m_now.grass, r40), curb = m_curb.To(m_now.curb, r20);
        const float scrape = m_scrape.To(m_now.scrape, r20), side = m_scrapePan.To(m_now.scrapePan, r40);
        const float pace = std::min(1.0f, v / 60), roll = std::min(1.0f, v / 12);

        m_gust += (m_noise() - m_gust) * 0.0002f;   // slow changes, so that it does not hiss evenly
        m_wind.Run(m_noise());
        m_road.Run(m_noise());
        float mono = near * (0.30f * pace * pace * (1 + 12 * m_gust) * m_wind.low + 0.30f * pace * m_road.low);
        if (grass > 1e-4f) {
          if (m_noise() > 0.9995f - 0.0005f * roll) m_bump = 1;
          m_bump *= 0.9985f;
          m_dirt.Run(m_noise() * (0.5f + m_bump));
          mono += near * grass * roll * (0.35f + 0.5f * pace) * 1.3f * m_dirt.low;
        }
        if (curb > 1e-4f) {   // ribs every 0.7 m
          m_rib = Dsp::Wrap(m_rib + v / 0.7f / kSampleRate);
          m_ribs.Run((m_rib < 0.35f ? 1.0f : -0.55f) + 0.25f * m_noise());
          mono += near * curb * roll * 0.45f * m_ribs.low;
        }
        left[i] += mono;
        right[i] += mono;
        if (scrape > 1e-4f) {
          m_chatter += (std::fabs(m_noise()) * 2 - m_chatter) * 0.004f;
          const float x = m_noise() * m_chatter;
          m_steel.Run(x);
          m_grind.Run(x);
          const float s = scrape * (1.3f * m_steel.band + 1.5f * m_grind.band);
          left[i] += s * (1 - std::max(0.0f, side));
          right[i] += s * (1 + std::min(0.0f, side));
        }
        const float master = m_master.To(m_now.master, r40);
        left[i] *= master;
        right[i] *= master;
      }
      for (Hit &h : m_hits) if (h.on) RunHit(h, left, right, n);
      for (int i = 0; i < n; i++) {
        const float level = m_level.To(m_nowVolume, r5);
        out[2 * i] = level * Dsp::SoftClip(left[i]);
        out[2 * i + 1] = level * Dsp::SoftClip(right[i]);
      }
    }

    void RunEngine(Engine &e, const CarSound &want, float *left, float *right, int n)
    {
      static const float r15 = Dsp::Rate(0.015), r30 = Dsp::Rate(0.03), r50 = Dsp::Rate(0.05);
      static const float uneven[6] = {1.0f, 0.82f, 1.05f, 0.88f, 0.96f, 0.80f};
      const float wantLeft = want.gain * (1 - std::max(0.0f, want.pan)), wantRight = want.gain * (1 + std::min(0.0f, want.pan));
      if (want.gain < 1e-3f && e.left.v + e.right.v < 1e-3f) {   // out of earshot
        e.rpm.v = want.rpm;
        return;
      }
      const float rev = std::clamp((e.rpm.v - 900) / 6300, 0.0f, 1.0f), load = e.load.v;
      const float reach = 0.35f + 0.65f * std::min(1.0f, want.gain * 1.6f);   // far away the high notes are lost
      e.dc.Tune(28, 0.7f);
      e.boom.Tune(125, 1.6f);
      e.throat.Tune(430 + 120 * rev, 2.0f);
      e.rasp.Tune(1250 + 500 * rev, 1.8f);
      e.tone.Tune(reach * (900 + 650 * rev + load * (1900 + 2600 * rev)), 0.7f);
      e.air.Tune(700 + 1500 * rev, 0.8f);
      e.scrub.Tune(1100, 0.7f);
      const float wantFront = want.squealFront, wantRear = want.squealRear;
      for (int i = 0; i < n; i++) {
        const float rpm = e.rpm.To(want.rpm * want.pitch, r30), l = e.load.To(want.load, r15);
        e.phase += rpm / 20 / kSampleRate;
        e.cut = Dsp::Wrap(e.cut + 14.0f / kSampleRate);
        if (e.phase >= 1) {
          e.phase -= 1;
          e.cylinder = (e.cylinder + 1) % 6;
          e.before = e.pulse;
          e.pulse = uneven[e.cylinder] * (1 + (0.16f - 0.08f * l) * m_noise());
          if (want.limiter && e.cut < 0.5f) e.pulse *= 0.1f;
        }
        const float width = (0.17f - 0.07f * l) * (0.4f + 0.6f * rev), a = e.phase / width, b = (e.phase + 1) / width;
        const float puff = e.pulse * a * std::exp(1 - a) + e.before * b * std::exp(1 - b);
        e.dc.Run(puff);
        const float x = e.dc.high;
        e.boom.Run(x);
        e.throat.Run(x);
        e.rasp.Run(x);
        e.air.Run(m_noise() * (0.25f + puff));
        e.tone.Run(0.55f * x + (0.5f + 0.4f * rev) * e.boom.band + (1.2f - 0.4f * rev) * e.throat.band + (0.3f + 0.5f * l) * e.rasp.band +
                   (0.05f + 0.35f * l) * e.air.band);
        const float drive = 0.8f + 1.4f * l;
        float s = (0.27f + (0.16f + 0.14f * rev) * l) * Dsp::SoftClip(drive * e.tone.low);

        const float front = e.front.To(wantFront, r50), rear = e.rear.To(wantRear, r50);
        if (front + rear > 1e-3f) {
          e.scrub.Run(m_noise());
          s += 0.16f * (front + rear) * e.scrub.band;
          s += Squeal(e, 0, front, 1010 * want.pitch) + Squeal(e, 1, rear, 790 * want.pitch);
        }
        left[i] += s * e.left.To(wantLeft, r30);
        right[i] += s * e.right.To(wantRight, r30);
      }
    }

    // Rubber that sticks and slips: a tone that wanders in pitch and strength, lower the more
    // the tire slides.
    float Squeal(Engine &e, int axle, float amount, float hz)
    {
      if (amount < 1e-3f) return 0;
      e.drift[axle] += (m_noise() - e.drift[axle]) * 0.0006f;
      e.rough[axle] += (m_noise() - e.rough[axle]) * 0.006f;
      float &p = e.squeal[axle];
      p = Dsp::Wrap(p + hz * (1.06f - 0.18f * amount + 3 * e.drift[axle]) / kSampleRate);
      const float tone = Dsp::Sine(p) + 0.45f * Dsp::Sine(2 * p) + 0.22f * Dsp::Sine(3 * p);
      return 0.13f * std::sqrt(amount) * std::clamp(0.7f + 6 * e.rough[axle], 0.0f, 1.4f) * tone;
    }

    void StartHit(const HitSound &h)
    {
      Hit *slot = &m_hits[0];
      for (Hit &x : m_hits) {
        if (!x.on) { slot = &x; break; }
        if (x.t > slot->t) slot = &x;   // all busy: replace the oldest
      }
      static const float wall[kModes] = {187, 291, 463, 742, 1130, 1810}, body[kModes] = {342, 527, 905, 1390, 2130, 3240};
      const float s = std::clamp(h.strength, 0.0f, 1.0f);
      *slot = Hit();
      slot->on = true;
      slot->metal = h.metal;
      slot->strength = s;
      slot->left = h.gain * (1 - std::max(0.0f, h.pan));
      slot->right = h.gain * (1 + std::min(0.0f, h.pan));
      for (int i = 0; i < kModes; i++) {   // heavier hits ring lower and longer
        slot->step[i] = (h.metal ? body[i] : wall[i]) * (1.12f - 0.22f * s) * (1 + 0.07f * m_noise()) / kSampleRate;
        slot->amp[i] = (0.7f + 0.3f * m_noise()) / (1 + 0.45f * i);
        slot->fade[i] = 1 - Dsp::Rate((h.metal ? 0.07 : 0.10) * (0.6 + 0.9 * s) / (1 + 0.25 * i));
      }
      slot->dull.Tune(h.metal ? 700 : 420, 0.8f);
      slot->bright.Tune(h.metal ? 2600 : 1700, 0.9f);
    }

    void RunHit(Hit &h, float *left, float *right, int n)
    {
      const float s = h.strength, length = 0.25f + 0.75f * s;
      const float thudTime = 0.05f + 0.09f * s, burstTime = 0.018f + 0.035f * s;
      const float loud = 0.25f + 1.25f * s, thudShare = h.metal ? 0.55f : 1.0f, ringShare = h.metal ? 0.5f : 0.28f;
      for (int i = 0; i < n; i++) {
        const float t = h.t;
        const float attack = std::min(1.0f, t * 1500);   // two thirds of a millisecond: no click
        h.thud = Dsp::Wrap(h.thud + (46 + (h.metal ? 95 : 70) * std::exp(-t * 28)) / kSampleRate);
        float x = thudShare * std::exp(-t / thudTime) * Dsp::Sine(h.thud);
        float ring = 0;
        for (int k = 0; k < kModes; k++) {
          h.ring[k] = Dsp::Wrap(h.ring[k] + h.step[k]);
          h.amp[k] *= h.fade[k];
          ring += h.amp[k] * Dsp::Sine(h.ring[k]);
        }
        x += ringShare * ring;
        // the blow itself, then bits and pieces after a hard one
        if (m_noise() > 0.9985f) h.crunch = s * s * std::fabs(m_noise());
        h.crunch *= 0.997f;
        const float burst = std::exp(-t / burstTime) + 0.9f * h.crunch * std::exp(-t / 0.18f);
        const float noise = m_noise() * burst;
        h.dull.Run(noise);
        h.bright.Run(noise);
        x += 1.1f * h.dull.low + 0.7f * h.bright.band;
        x *= loud * attack * std::min(1.0f, (length - t) * 20);
        left[i] += h.left * x;
        right[i] += h.right * x;
        h.t += 1.0f / kSampleRate;
        if (h.t >= length) { h.on = false; return; }
      }
    }
  };
}

#endif
