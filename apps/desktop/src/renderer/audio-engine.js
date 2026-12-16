function arrayBufferToBase64(buf) {
  const bytes = new Uint8Array(buf);
  let binary = "";
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function base64ToInt16(b64) {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2));
}

/**
 * Unified Chromium audio engine: shares a single AudioContext between mic capture
 * (with AEC3/NS/AGC) and TTS playback (via a GainNode) so echo cancellation stays aligned.
 */
export class VoiceAudioEngine {
  constructor(callbacks) {
    this.cb = callbacks;
    this.ctx = null;
    this.stream = null;
    this.worklet = null;
    this.silentSink = null;
    this.gain = null;
    this.activeSources = new Set();
    this.nextPlayTime = 0;
    this.running = false;
    this.lastSpeech = false;
  }

  async ensureContext() {
    if (!this.ctx) {
      this.ctx = new AudioContext({ latencyHint: "interactive" });
      this.gain = this.ctx.createGain();
      this.gain.gain.value = 1.0;
      this.gain.connect(this.ctx.destination);
    }
    if (this.ctx.state === "suspended") {
      await this.ctx.resume();
    }
  }

  async start() {
    if (this.running) return;
    await this.ensureContext();
    await this.ctx.audioWorklet.addModule("./pcm-worklet.js");
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
      video: false,
    });
    const source = this.ctx.createMediaStreamSource(this.stream);
    this.worklet = new AudioWorkletNode(this.ctx, "pcm16-vad-processor");
    this.worklet.port.onmessage = (ev) => {
      const { pcm, rms, level, speechActive } = ev.data;
      this.cb.onLevel?.(level);
      // While TTS is playing out of speakers, require stronger near-field energy so residual
      // speaker echo does not falsely soft-pause mouse/keyboard writes (Qwen's echo-aware VAD
      // and partial transcripts still handle softer interruptions).
      const ttsPlaying = this.activeSources.size > 0;
      const effectiveSpeech = ttsPlaying ? rms >= 0.06 : speechActive;
      if (effectiveSpeech !== this.lastSpeech) {
        this.lastSpeech = effectiveSpeech;
      }
      // Send VAD on every frame so the core tracks exact 80 ms speech / 600 ms silence windows.
      this.cb.onVad?.(effectiveSpeech);
      this.cb.onPcmBase64?.(arrayBufferToBase64(pcm));
    };
    source.connect(this.worklet);
    // Connect worklet to a zero-gain sink so Chromium never throttles the audio graph,
    // while keeping mic sidetone completely silent.
    this.silentSink = this.ctx.createGain();
    this.silentSink.gain.value = 0;
    this.worklet.connect(this.silentSink);
    this.silentSink.connect(this.ctx.destination);
    this.running = true;
  }

  stop() {
    this.running = false;
    this.lastSpeech = false;
    if (this.worklet) {
      this.worklet.disconnect();
      this.worklet = null;
    }
    if (this.silentSink) {
      this.silentSink.disconnect();
      this.silentSink = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    this.cancelPlayback();
    this.cb.onLevel?.(0);
  }

  duck(enable) {
    if (!this.ctx || !this.gain) return;
    const target = enable ? 0.16 : 1.0;
    const now = this.ctx.currentTime;
    this.gain.gain.cancelScheduledValues(now);
    this.gain.gain.setTargetAtTime(target, now, enable ? 0.015 : 0.08);
  }

  async playPcm16Base64(b64, sampleRate = 24000) {
    await this.ensureContext();
    const samples = base64ToInt16(b64);
    if (samples.length === 0) return;
    const buf = this.ctx.createBuffer(1, samples.length, sampleRate);
    const ch = buf.getChannelData(0);
    for (let i = 0; i < samples.length; i++) {
      ch[i] = samples[i] / 32768;
    }
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.gain);
    const now = this.ctx.currentTime;
    if (this.nextPlayTime < now + 0.01) {
      this.nextPlayTime = now + 0.015;
    }
    src.start(this.nextPlayTime);
    this.nextPlayTime += buf.duration;
    this.activeSources.add(src);
    src.onended = () => this.activeSources.delete(src);
  }

  cancelPlayback() {
    for (const src of this.activeSources) {
      try {
        src.stop();
      } catch {
        // ignore
      }
    }
    this.activeSources.clear();
    if (this.ctx) {
      this.nextPlayTime = this.ctx.currentTime;
    }
    this.duck(false);
  }
}
