# Plan: recognising the user's voice (not started)

## Problem
Nothing in the speech pipeline can tell the user from a TV, a roommate or a phone. Every filter asks "is this loud?" or "is this speech?", never "is this *their* speech?":
- **browser** noise suppression and loudness threshold
- **Whisper's** speech detector (Silero VAD)
- the `no_speech_prob` / `avg_logprob` limits

The wake word protects the idle state. In the 20 s follow-up window after each reply, anything clear enough is answered.

## Two different ideas
- **Fine-tuning Whisper on the user's voice** improves *accuracy* for their accent. It does **not** reject other speakers. It needs hours of labelled audio and a GPU. The vocabulary hint (names and teams in `initial_prompt`) gets part of this for free.
- **A voiceprint (speaker verification)** decides *who* is speaking. This is the idea that filters background voices.

## Design
1. **Enrolment.** The user reads for about 30 s, once, and a pretrained speaker model turns it into an embedding (ECAPA-TDNN from SpeechBrain, or Resemblyzer). The embedding is stored on the profile in SQLite.
2. **Per clip.** Compute the clip's embedding and its cosine similarity to the stored print. This adds roughly 50–150 ms on CPU.
3. **Ways in for anyone**, so a visitor (e.g. a cousin) can still ask something:
   - saying the wake word ("Hi Ronnie") always skips the check
   - pressing the talk button always skips the check
   - the voiceprint only filters speech that arrives *without* those, mainly the follow-up window
4. **Later:**
   - household voiceprints (several people per profile)
   - an optional guest mode that pauses the check
   - picking the profile by voice in multi-profile mode
5. **Short clips** (under about 1.5 s, e.g. "yes") give weak voiceprints. Accept borderline scores for short replies, so "yes" to Ronnie's own question isn't ignored.
6. **Drift.** Voices change with a cold, tiredness, or a different mic or distance. Move the stored print slowly toward each confidently matched clip, and keep some slack in the cut-off.
7. **Privacy.** A voiceprint is biometric data:
   - store it locally only and never send it anywhere
   - add a "Delete my voiceprint" button on the caregiver dashboard

## First step: measure before building
Add `python -m app.voiceid`:
- `enroll --seconds 30 --out me.npy`
- `score me.npy clip1.wav clip2.wav ...`, which prints a similarity score per clip

Record the user, the TV, a roommate and a phone video. If the scores separate clearly (e.g. user ≈ 0.7–0.8, others < 0.4), build the feature. If they overlap, a closer or directional microphone will help more.
