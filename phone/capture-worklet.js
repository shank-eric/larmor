// Capture worklet: turns the mic (at the AudioContext's rate, usually 44.1 or 48 kHz)
// into 16 kHz int16 frames of 20 ms (320 samples) and posts each one to input.js.
// It only emits while a press is active ({active: true} message), and starts each
// press with a clean resampler. The downsample averages the input samples that fall
// inside each output sample (a box filter), which is enough for speech.
class LarmorCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.targetRate = 16000;
    this.frameSamples = 320;
    this.active = false;
    this.reset();
    this.port.onmessage = (event) => {
      if (event.data && event.data.type === "active") {
        this.active = !!event.data.on;
        this.reset();
      }
    };
  }

  reset() {
    this.step = sampleRate / this.targetRate;   // input samples per output sample
    this.sum = 0;
    this.count = 0;
    this.pos = 0;                                // input samples seen since the last output
    this.frame = new Int16Array(this.frameSamples);
    this.filled = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!this.active || !channel) {
      return true;
    }
    for (let i = 0; i < channel.length; i++) {
      this.sum += channel[i];
      this.count += 1;
      this.pos += 1;
      if (this.pos >= this.step) {
        this.pos -= this.step;
        const value = Math.max(-1, Math.min(1, this.sum / this.count));
        this.frame[this.filled++] = value < 0 ? value * 32768 : value * 32767;
        this.sum = 0;
        this.count = 0;
        if (this.filled === this.frameSamples) {
          this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
          this.frame = new Int16Array(this.frameSamples);
          this.filled = 0;
        }
      }
    }
    return true;
  }
}
registerProcessor("larmor-capture", LarmorCapture);
