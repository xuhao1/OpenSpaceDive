/**
 * Chromium AudioWorkletProcessor running off the main thread.
 * - Downsamples mic input (already processed by Chromium AEC3/NS/AGC) to 16 kHz mono PCM16 LE.
 * - Emits 20 ms chunks (320 samples) plus RMS energy level and a lightweight local VAD flag
 *   for instant Tier-0 TTS ducking and Tier-1 write-gate soft pause.
 */
class Pcm16VadProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.frameSamples = 320; // 20 ms @ 16 kHz
    this.ratio = sampleRate / this.targetRate;
    this.phase = 0;
    this.pending = [];
    this.threshold = 0.015;
    this.hangoverFrames = 9; // ~180 ms
    this.hangover = 0;
    this.speechActive = false;

    this.port.onmessage = (ev) => {
      if (ev.data && typeof ev.data.threshold === "number") {
        this.threshold = ev.data.threshold;
      }
    };
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const ch = input[0];

    while (this.phase < ch.length) {
      const idx = Math.floor(this.phase);
      const frac = this.phase - idx;
      const a = ch[idx] || 0;
      const b = ch[idx + 1] !== undefined ? ch[idx + 1] : a;
      const sample = Math.max(-1, Math.min(1, a + (b - a) * frac));
      this.pending.push(sample);
      this.phase += this.ratio;
    }
    this.phase -= ch.length;

    while (this.pending.length >= this.frameSamples) {
      const slice = this.pending.splice(0, this.frameSamples);
      const pcm = new Int16Array(this.frameSamples);
      let sumSq = 0;
      for (let i = 0; i < this.frameSamples; i++) {
        const s = slice[i];
        sumSq += s * s;
        pcm[i] = s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff);
      }
      const rms = Math.sqrt(sumSq / this.frameSamples);
      const db = rms > 0 ? 20 * Math.log10(rms) : -60;
      const level = Math.max(0, Math.min(1, (db + 55) / 50));

      if (rms >= this.threshold) {
        this.hangover = this.hangoverFrames;
        this.speechActive = true;
      } else if (this.hangover > 0) {
        this.hangover--;
      } else {
        this.speechActive = false;
      }

      this.port.postMessage(
        {
          pcm: pcm.buffer,
          rms,
          level,
          speechActive: this.speechActive,
        },
        [pcm.buffer],
      );
    }
    return true;
  }
}

registerProcessor("pcm16-vad-processor", Pcm16VadProcessor);
