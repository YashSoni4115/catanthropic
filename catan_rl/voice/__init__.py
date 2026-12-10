"""Bot voices for the web app (Specs VA0, VA1; docs/voice.md).

Talk is output only: nothing in this package is read by an agent, valuer, trade rule or the env.
A line is a pure function of the speaker-listener shared view (shared.py), the speaker's voice
profile (profile.py) and a voice RNG seeded from integers only (profile.voice_rng).
"""
