import React, { useState, useRef, useEffect } from 'react';
import { Mic, Square, Loader2, Send, Volume2, Sparkles, Radio, Waves, ArrowRight } from 'lucide-react';

interface VoiceRecorderProps {
  onQuerySubmit: (query: string, audioFile?: File) => void;
  isLoading: boolean;
}

const SAMPLE_QUESTIONS = [
  "What is Hacker House Goa 2026?",
  "How does Sarvam STT process Indian languages?",
  "Explain Hybrid Retrieval and RRF Score Fusion.",
  "What are the 4 chunking strategies implemented?",
  "How do Grounding Guardrails prevent hallucinations?"
];

export const VoiceRecorder: React.FC<VoiceRecorderProps> = ({ onQuerySubmit, isLoading }) => {
  const [isRecording, setIsRecording] = useState(false);
  const [recordingTime, setRecordingTime] = useState(0);
  const [textInput, setTextInput] = useState('');
  const [audioLevels, setAudioLevels] = useState<number[]>([10, 20, 15, 30, 25, 40, 20, 15]);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);
  const animationRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, []);

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunksRef.current = [];
      const mediaRecorder = new MediaRecorder(stream);
      mediaRecorderRef.current = mediaRecorder;

      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onstop = () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/wav' });
        const audioFile = new File([audioBlob], 'voice_input.wav', { type: 'audio/wav' });
        onQuerySubmit('', audioFile);
        stream.getTracks().forEach((track) => track.stop());
      };

      mediaRecorder.start();
      setIsRecording(true);
      setRecordingTime(0);

      timerRef.current = window.setInterval(() => {
        setRecordingTime((prev) => prev + 1);
      }, 1000);

      const animateWave = () => {
        setAudioLevels([
          Math.floor(Math.random() * 60) + 10,
          Math.floor(Math.random() * 90) + 10,
          Math.floor(Math.random() * 80) + 15,
          Math.floor(Math.random() * 100) + 20,
          Math.floor(Math.random() * 70) + 15,
          Math.floor(Math.random() * 95) + 10,
          Math.floor(Math.random() * 50) + 10,
          Math.floor(Math.random() * 40) + 10,
        ]);
        animationRef.current = requestAnimationFrame(animateWave);
      };
      animateWave();
    } catch (err) {
      console.warn('Microphone permission denied or not available, using text prompt mode:', err);
      alert('Microphone access unavailable or blocked. Please type your query in the input field.');
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      if (timerRef.current) clearInterval(timerRef.current);
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    }
  };

  const handleTextSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (textInput.trim() && !isLoading) {
      onQuerySubmit(textInput.trim());
    }
  };

  return (
    <div className="bg-[#042e22] border-2 border-[#ffd000] rounded-2xl p-6 lg:p-10 shadow-[6px_6px_0px_#021a12] relative overflow-hidden my-6">
      {/* Editorial Decorative Background Label */}
      <div className="absolute -top-3 right-6 bg-[#ff007a] text-white font-mono font-black text-[10px] px-3 py-1 uppercase tracking-widest border-2 border-[#022218] shadow-[2px_2px_0px_#ffd000]">
        VOICE-FIRST KNOWLEDGE SEARCH
      </div>

      <div className="flex flex-col items-center text-center max-w-3xl mx-auto">
        <div className="inline-flex items-center gap-2 px-3.5 py-1 rounded-full bg-[#ffd000] text-[#022218] font-mono text-xs font-black uppercase tracking-wider mb-4 border-2 border-[#022218] shadow-[2px_2px_0px_#ff007a]">
          <Radio className="w-3.5 h-3.5 text-[#ff007a]" />
          <span>Sarvam STT • Groq Llama 3.3 70B • FAISS + BM25 Hybrid</span>
        </div>

        <h2 className="text-3xl sm:text-4xl font-black font-serif-editorial tracking-tight text-[#ffd000] mb-3">
          SPEAK OR TYPE YOUR QUESTION
        </h2>
        <p className="text-sm text-[#f8f5ec]/80 mb-8 max-w-xl font-sans leading-relaxed">
          Tap the microphone to speak in Indic languages or English, or enter a query directly into the search bar.
        </p>

        {/* Large Retro Microphone Display */}
        <div className="relative mb-8 flex flex-col items-center">
          <button
            onClick={isRecording ? stopRecording : startRecording}
            disabled={isLoading}
            className={`w-28 h-28 rounded-full flex items-center justify-center transition-all transform active:scale-95 border-4 border-[#022218] relative z-10 ${
              isRecording
                ? 'bg-[#ff007a] text-white animate-pulse shadow-[0_0_0_8px_#ffd000]'
                : isLoading
                ? 'bg-[#053325] text-[#f8f5ec]/40 cursor-not-allowed'
                : 'bg-[#ffd000] hover:bg-[#ffe14d] text-[#022218] shadow-[6px_6px_0px_#ff007a] hover:translate-x-[-2px] hover:translate-y-[-2px]'
            }`}
          >
            {isLoading ? (
              <Loader2 className="w-12 h-12 animate-spin text-[#ff007a]" />
            ) : isRecording ? (
              <Square className="w-12 h-12 fill-current text-white" />
            ) : (
              <Mic className="w-12 h-12 text-[#022218]" />
            )}
          </button>

          {/* Recording Wave Indicator */}
          {isRecording && (
            <div className="mt-5 flex flex-col items-center gap-2">
              <div className="flex items-center gap-1.5 h-9 bg-[#022218] px-4 py-2 rounded-lg border-2 border-[#ff007a]">
                {audioLevels.map((lvl, idx) => (
                  <div
                    key={idx}
                    className="w-2 bg-[#ffd000] rounded-sm transition-all duration-75"
                    style={{ height: `${lvl}%` }}
                  ></div>
                ))}
              </div>
              <div className="text-xs font-mono font-black text-[#ff007a] flex items-center gap-2 uppercase tracking-wider bg-[#022218] px-3 py-1 rounded border border-[#ff007a]">
                <span className="w-2 h-2 rounded-full bg-[#ff007a] animate-ping"></span>
                <span>RECORDING IN PROGRESS ({recordingTime}s)</span>
              </div>
            </div>
          )}

          {!isRecording && !isLoading && (
            <span className="mt-3 text-xs font-mono font-bold uppercase tracking-wider text-[#ffd000] bg-[#022218] px-3 py-1 rounded border border-[#0d5c45]">
              TAP TO RECORD VOICE QUERY
            </span>
          )}
        </div>

        {/* Text Input Prompt */}
        <form onSubmit={handleTextSubmit} className="w-full max-w-xl flex items-center gap-2 mb-6">
          <div className="relative flex-1">
            <input
              type="text"
              value={textInput}
              onChange={(e) => setTextInput(e.target.value)}
              placeholder="Or type your search question here..."
              disabled={isLoading || isRecording}
              className="w-full bg-[#022218] border-2 border-[#0d5c45] focus:border-[#ffd000] rounded-xl px-4 py-3 text-sm text-[#f8f5ec] placeholder-[#f8f5ec]/40 focus:outline-none transition-all font-sans"
            />
          </div>
          <button
            type="submit"
            disabled={!textInput.trim() || isLoading || isRecording}
            className="px-6 py-3 rounded-xl bg-[#ffd000] hover:bg-[#ffe14d] text-[#022218] font-black text-sm flex items-center gap-2 transition-all border-2 border-[#022218] shadow-[3px_3px_0px_#ff007a] disabled:opacity-50"
          >
            {isLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Send className="w-4 h-4" />}
            <span className="hidden sm:inline uppercase tracking-wider">Search</span>
          </button>
        </form>

        {/* Sample Queries */}
        <div className="w-full flex flex-wrap items-center justify-center gap-2">
          <span className="text-xs font-mono font-bold text-[#ffd000] uppercase tracking-wider mr-1">
            SAMPLE QUERIES:
          </span>
          {SAMPLE_QUESTIONS.map((q, idx) => (
            <button
              key={idx}
              onClick={() => {
                setTextInput(q);
                onQuerySubmit(q);
              }}
              disabled={isLoading}
              className="text-xs bg-[#022218] hover:bg-[#ffd000] text-[#f8f5ec] hover:text-[#022218] px-3 py-1.5 rounded-lg border border-[#0d5c45] hover:border-[#022218] transition-all font-medium text-left shadow-[2px_2px_0px_#021a12]"
            >
              {q}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};

