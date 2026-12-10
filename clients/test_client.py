#!/usr/bin/env python3
"""
Test client for the streaming transcription server (WebSocket protocol 2).

Sends `start`, streams audio, sends `commit` and waits for the `final`.
Supports several input modes:
1. WAV file (--file)
2. Microphone (--mic)
3. Signal generator (--generate)
"""

import asyncio
import websockets
import json
import base64
import struct
import wave
import sys
import argparse
import math
import numpy as np
import sounddevice as sd
from pathlib import Path

class AudioGenerator:
    """Audio signal generator for tests"""
    
    @staticmethod
    def silence(duration_sec, sample_rate=16000):
        return np.zeros(int(duration_sec * sample_rate), dtype=np.float32)
    
    @staticmethod
    def white_noise(duration_sec, sample_rate=16000, amplitude=0.1):
        return np.random.uniform(-amplitude, amplitude, int(duration_sec * sample_rate)).astype(np.float32)
    
    @staticmethod
    def tone(duration_sec, freq=440, sample_rate=16000, amplitude=0.5):
        t = np.linspace(0, duration_sec, int(duration_sec * sample_rate), False)
        return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    
    @staticmethod
    def sweep(duration_sec, start_freq=200, end_freq=2000, sample_rate=16000, amplitude=0.5):
        t = np.linspace(0, duration_sec, int(duration_sec * sample_rate), False)
        # Linear instantaneous frequency
        freqs = np.linspace(start_freq, end_freq, len(t))
        phases = 2 * np.pi * np.cumsum(freqs) / sample_rate
        return (amplitude * np.sin(phases)).astype(np.float32)

class TranscriptionClient:
    def __init__(self, server_url="ws://localhost:9001"):
        self.server_url = server_url
        self.ws = None
        self.running = False
        self.received_final = False
    
    async def connect(self):
        """Connect to the WebSocket server"""
        print(f"🔌 Connecting to {self.server_url}...")
        
        ssl_context = None
        if self.server_url.startswith("wss://"):
            import ssl
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE

        self.ws = await websockets.connect(
            self.server_url,
            ssl=ssl_context
        )
        print("✓ Connected")
    
    async def start(self, language="es", token=None, partials=None, endpointing_ms=None):
        """Send `start` and wait for `ready`. Returns True when the session is ready."""
        start_msg = {
            "type": "start",
            "protocol": 2,
            "language": language,
        }

        if token:
            start_msg["token"] = token

        if partials is not None:
            start_msg["partials"] = partials

        if endpointing_ms is not None:
            start_msg["endpointing"] = {"silence_ms": endpointing_ms}

        # Never print the token
        shown = {k: v for k, v in start_msg.items() if k != "token"}
        print(f"⚙️  Sending start: {shown}")
        await self.ws.send(json.dumps(start_msg))
        
        # Wait for the "ready" response
        response = await self.ws.recv()
        msg = json.loads(response)
        
        if msg["type"] == "ready":
            print(f"✓ Server ready: {msg}")
            return True
        print(f"❌ Unexpected response: {msg}")
        return False
    
    async def send_audio_chunk(self, float_samples, sample_rate=16000):
        """Send one audio chunk (float32 array)"""
        # Convert to bytes (float32 little-endian)
        audio_bytes = float_samples.tobytes()
        
        await self.ws.send(audio_bytes)

    async def send_audio_file(self, wav_path, chunk_duration_ms=500):
        """Send a WAV file in chunks"""
        print(f"📁 Loading audio: {wav_path}")
        
        with wave.open(str(wav_path), 'rb') as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            sample_width = wf.getsampwidth()
            
            print(f"   Format: {channels} channel(s), {sample_rate}Hz, {sample_width*8}bits")
            
            if sample_rate != 16000:
                print(f"⚠️  Warning: expected 16kHz, but the audio is {sample_rate}Hz")
            
            chunk_samples = int(sample_rate * chunk_duration_ms / 1000)
            
            print(f"📤 Sending audio in {chunk_duration_ms}ms chunks...")
            self.running = True
            
            chunk_num = 0
            while self.running:
                frames = wf.readframes(chunk_samples)
                if not frames:
                    break
                
                # Convert raw bytes to numpy float32
                if sample_width == 2: # int16
                    samples = np.frombuffer(frames, dtype=np.int16)
                    float_samples = samples.astype(np.float32) / 32768.0
                elif sample_width == 4: # float32
                    float_samples = np.frombuffer(frames, dtype=np.float32)
                else:
                    print(f"❌ Unsupported format: {sample_width*8}bits")
                    return

                if channels > 1:
                    float_samples = float_samples[::channels] # Keep only the first channel
                
                await self.send_audio_chunk(float_samples, sample_rate)
                chunk_num += 1
                
                await asyncio.sleep(chunk_duration_ms / 1000.0)
                await self.process_pending_messages()

            print(f"✓ Sent {chunk_num} chunks")

    async def send_generated_audio(self, type, duration, freq=440, chunk_duration_ms=100):
        """Send generated audio"""
        print(f"🎹 Generating: {type} ({duration}s)")
        
        sample_rate = 16000
        
        if type == "silence":
            audio = AudioGenerator.silence(duration, sample_rate)
        elif type == "noise":
            audio = AudioGenerator.white_noise(duration, sample_rate)
        elif type == "tone":
            audio = AudioGenerator.tone(duration, freq, sample_rate)
        elif type == "sweep":
            audio = AudioGenerator.sweep(duration, sample_rate=sample_rate)
        else:
            print(f"❌ Unknown type: {type}")
            return

        chunk_samples = int(sample_rate * chunk_duration_ms / 1000)
        total_samples = len(audio)
        
        self.running = True
        for i in range(0, total_samples, chunk_samples):
            if not self.running: break
            
            chunk = audio[i:i + chunk_samples]
            await self.send_audio_chunk(chunk, sample_rate)
            
            # Simulate real time
            await asyncio.sleep(chunk_duration_ms / 1000.0)
            await self.process_pending_messages()

        print("✓ Generation finished")

    async def send_microphone_audio(self, chunk_duration_ms=100):
        """Capture and send microphone audio"""
        print("🎤 Listening to the microphone... (press Ctrl+C to stop)")
        
        sample_rate = 16000
        chunk_samples = int(sample_rate * chunk_duration_ms / 1000)
        queue = asyncio.Queue()
        loop = asyncio.get_event_loop()
        
        def callback(indata, frames, time, status):
            if status:
                print(status, file=sys.stderr)
            loop.call_soon_threadsafe(queue.put_nowait, indata.copy())
        
        self.running = True
        try:
            with sd.InputStream(samplerate=sample_rate, channels=1, 
                              blocksize=chunk_samples, callback=callback, dtype='float32'):
                while self.running:
                    indata = await queue.get()
                    # indata is (frames, channels); we want a flat array
                    flat_data = indata.flatten()
                    await self.send_audio_chunk(flat_data, sample_rate)
                    await self.process_pending_messages()
                    
        except KeyboardInterrupt:
            print("\n🛑 Stopping recording...")
        except Exception as e:
            print(f"❌ Microphone error: {e}")

    async def process_pending_messages(self):
        """Process incoming messages without blocking"""
        try:
            while True:
                response = await asyncio.wait_for(self.ws.recv(), timeout=0.001)
                await self.handle_message(response)
        except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed):
            pass
    
    async def send_commit(self):
        """End the current utterance; the server answers with a `final`"""
        await self.ws.send(json.dumps({"type": "commit"}))
        print("🏁 Commit sent")
    
    async def handle_message(self, message):
        """Handle a server message"""
        try:
            msg = json.loads(message)
            msg_type = msg.get("type")
            
            if msg_type == "segment":
                print(f"🟢 [{msg.get('start_ms')}-{msg.get('end_ms')} ms] {msg.get('text', '')}")

            elif msg_type == "partial":
                print(f"⚪ {msg.get('text', '')}")

            elif msg_type == "final":
                extra = ""
                if msg.get("reason"):
                    extra = f" (reason: {msg['reason']}, complete: {msg.get('complete')})"
                print(f"🔴 {msg.get('text', '')}{extra}")
                self.received_final = True
            
            elif msg_type == "warning":
                print(f"⚠️  Server: [{msg.get('code')}] {msg.get('message')}")

            elif msg_type == "error":
                print(f"❌ Server error: [{msg.get('code')}] {msg.get('message')}")
            
        except Exception as e:
            print(f"Error parsing msg: {e}")
    
    async def close(self):
        """Close the connection"""
        self.running = False
        if self.ws:
            await self.ws.close()
            print("👋 Disconnected")


async def main():
    parser = argparse.ArgumentParser(description="Test client for the transcription server")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", type=str, help="WAV file to send")
    group.add_argument("--mic", action="store_true", help="Use the microphone")
    group.add_argument("--generate", choices=["silence", "noise", "tone", "sweep"], help="Generate synthetic audio")
    
    parser.add_argument("--duration", type=float, default=5.0, help="Duration for generated audio (seconds)")
    parser.add_argument("--freq", type=float, default=440.0, help="Tone frequency (Hz)")
    parser.add_argument("--url", type=str, default="ws://localhost:9001", help="Server URL")
    parser.add_argument("--token", type=str, help="Authentication token")
    parser.add_argument("--partials", choices=["on", "off"], default="on", help="Ask for partial transcripts (default: on)")
    parser.add_argument("--endpointing-ms", type=int, metavar="N",
                        help="Let the server end the utterance after N ms of silence (200-10000; default: off)")
    
    args = parser.parse_args()
    
    client = TranscriptionClient(server_url=args.url)
    
    try:
        await client.connect()
        if not await client.start(token=args.token, partials=(args.partials == "on"),
                                  endpointing_ms=args.endpointing_ms):
            await client.close()
            return
        
        if args.file:
            if not Path(args.file).exists():
                print(f"❌ File not found: {args.file}")
                return
            await client.send_audio_file(args.file)
            
        elif args.mic:
            await client.send_microphone_audio()
            
        elif args.generate:
            await client.send_generated_audio(args.generate, args.duration, args.freq)
            
    except KeyboardInterrupt:
        print("\n👋 Recording interrupted by user. Fetching the last block of text...")
        client.running = False

    try:
        # Commit and wait for the final, whether it finished normally or was interrupted.
        # With --endpointing-ms the server may already have ended the utterance; the commit
        # then gets an empty final, which is what we wait for.
        if client.ws:
            # Ignore the final of an endpointing/silence cut: wait for the commit's own
            client.received_final = False
            await client.send_commit()
            
            print("⏳ Waiting for the final transcription...")
            # Reasonable timeout in case the server never sends the final
            t_end = asyncio.get_event_loop().time() + 10.0
            while not client.received_final and asyncio.get_event_loop().time() < t_end:
                await client.process_pending_messages()
                await asyncio.sleep(0.05)
                
            if not client.received_final:
                print("⚠️  Timed out without receiving the final")
            
    except Exception as e:
        print(f"❌ Fatal error: {e}")
    finally:
        await client.close()

if __name__ == "__main__":
    asyncio.run(main())
