#ifndef __RACER_SPEAKER_H__
#define __RACER_SPEAKER_H__

// Plays a Synth (audio.h) through raylib. The samples are made in the audio thread, so the
// sound goes on evenly when the picture stutters. Without a sound device nothing happens.

#include <raylib.h>
#include "audio.h"

namespace Racer
{
  class Speaker
  {
  public:
    Synth synth;

    bool Open()
    {
      InitAudioDevice();
      if (!IsAudioDeviceReady()) return false;
      m_stream = LoadAudioStream(kSampleRate, 32, 2);
      if (!IsAudioStreamValid(m_stream)) { CloseAudioDevice(); return false; }
      Playing() = &synth;   // raylib's callback has no room for a pointer of ours
      SetAudioStreamCallback(m_stream, [](void *out, unsigned int frames) {
        if (Synth *s = Playing()) s->Render((float *)out, (int)frames);
      });
      PlayAudioStream(m_stream);
      return m_open = true;
    }
    bool IsOpen() const { return m_open; }

    void Close()
    {
      if (!m_open) return;
      m_open = false;
      UnloadAudioStream(m_stream);   // the callback is not called after this
      CloseAudioDevice();
      Playing() = nullptr;
    }
    ~Speaker() { Close(); }

  private:
    AudioStream m_stream{};
    bool m_open = false;
    static Synth *&Playing()
    {
      static Synth *s = nullptr;
      return s;
    }
  };
}

#endif
