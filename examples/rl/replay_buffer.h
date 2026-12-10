#ifndef __RL_REPLAY_BUFFER_H__
#define __RL_REPLAY_BUFFER_H__

#include <random>
#include <vector>
#include "core.h"

namespace RL
{
  // Fixed-size ring buffer of transitions; the oldest is overwritten when full.
  template <class T>
  class ReplayBuffer
  {
  private:
    std::vector<T> m_buffer;
    size_t m_capacity;
    size_t m_next = 0;

  public:
    explicit ReplayBuffer(size_t capacity) : m_capacity(capacity) { m_buffer.reserve(capacity); }

    void Add(const T &item)
    {
      if (m_buffer.size() < m_capacity) m_buffer.push_back(item);
      else m_buffer[m_next] = item;
      m_next = (m_next + 1) % m_capacity;
    }

    const T &Sample() const
    {
      return m_buffer[std::uniform_int_distribution<size_t>(0, m_buffer.size() - 1)(Neural::Core::Rng())];
    }

    size_t Size() const { return m_buffer.size(); }
  };
}

#endif
