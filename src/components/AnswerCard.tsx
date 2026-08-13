import React, { useState } from 'react';
import { CheckCircle2, AlertTriangle, ShieldX, Copy, Check, Sparkles, MessageSquare, Quote } from 'lucide-react';
import { RAGQueryResponse } from '../types';

interface AnswerCardProps {
  response: RAGQueryResponse;
}

export const AnswerCard: React.FC<AnswerCardProps> = ({ response }) => {
  const [copied, setCopied] = useState(false);

  const copyToClipboard = () => {
    navigator.clipboard.writeText(response.answer);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const getGuardrailBadge = () => {
    switch (response.guardrail_status) {
      case 'PASSED':
        return (
          <div className="flex items-center gap-1.5 px-3 py-1 rounded bg-[#ffd000] text-[#022218] border-2 border-[#022218] shadow-[2px_2px_0px_#ff007a] text-xs font-mono font-black uppercase">
            <CheckCircle2 className="w-3.5 h-3.5 text-[#022218]" />
            <span>GROUNDED & VERIFIED</span>
          </div>
        );
      case 'OFF_TOPIC':
        return (
          <div className="flex items-center gap-1.5 px-3 py-1 rounded bg-[#ffd000] text-[#022218] border-2 border-[#022218] shadow-[2px_2px_0px_#ff007a] text-xs font-mono font-black uppercase">
            <AlertTriangle className="w-3.5 h-3.5 text-[#022218]" />
            <span>OFF-TOPIC QUERY</span>
          </div>
        );
      case 'GROUNDING_FAILED':
        return (
          <div className="flex items-center gap-1.5 px-3 py-1 rounded bg-[#ff007a] text-white border-2 border-[#022218] shadow-[2px_2px_0px_#ffd000] text-xs font-mono font-black uppercase">
            <ShieldX className="w-3.5 h-3.5" />
            <span>GROUNDING UNVERIFIED</span>
          </div>
        );
      case 'FLAGGED_UNSAFE':
        return (
          <div className="flex items-center gap-1.5 px-3 py-1 rounded bg-[#ff007a] text-white border-2 border-[#022218] shadow-[2px_2px_0px_#ffd000] text-xs font-mono font-black uppercase">
            <ShieldX className="w-3.5 h-3.5" />
            <span>FLAGGED UNSAFE</span>
          </div>
        );
      default:
        return null;
    }
  };

  return (
    <div className="bg-[#042e22] border-2 border-[#ffd000] rounded-2xl p-6 lg:p-8 shadow-[6px_6px_0px_#021a12] mb-8 relative">
      {/* Query Header */}
      <div className="flex items-start justify-between gap-4 pb-4 border-b-2 border-[#0d5c45] mb-6">
        <div className="flex items-start gap-3">
          <div className="p-2.5 rounded-lg bg-[#ffd000] text-[#022218] border-2 border-[#022218] shadow-[2px_2px_0px_#ff007a] mt-0.5">
            <Quote className="w-5 h-5 text-[#022218]" />
          </div>
          <div>
            <span className="text-[11px] font-mono font-black text-[#ffd000] uppercase tracking-wider">
              USER QUERY
            </span>
            <h3 className="text-lg sm:text-xl font-bold font-serif-editorial text-[#f8f5ec] mt-0.5 leading-snug">
              "{response.query}"
            </h3>
          </div>
        </div>

        {/* Guardrail Status */}
        <div className="shrink-0">{getGuardrailBadge()}</div>
      </div>

      {/* Answer Output */}
      <div className="mb-2">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-[#ff007a]" />
            <span className="text-xs font-mono font-black text-[#ffd000] uppercase tracking-wider">
              GEMINI LLM GENERATED ANSWER
            </span>
          </div>

          <div className="flex items-center gap-4">
            <div className="text-xs font-mono text-[#f8f5ec]">
              Confidence:{' '}
              <span className="font-bold text-[#ffd000]">
                {(response.confidence * 100).toFixed(0)}%
              </span>
            </div>
            <button
              onClick={copyToClipboard}
              className="flex items-center gap-1.5 text-xs font-mono font-bold text-[#022218] px-3 py-1 rounded bg-[#ffd000] border-2 border-[#022218] shadow-[2px_2px_0px_#ff007a] hover:bg-[#ffe14d] transition-all"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-[#022218]" /> : <Copy className="w-3.5 h-3.5 text-[#022218]" />}
              <span>{copied ? 'COPIED' : 'COPY'}</span>
            </button>
          </div>
        </div>

        <div className="p-6 rounded-xl bg-[#022218] border-2 border-[#0d5c45] text-[#f8f5ec] text-sm sm:text-base leading-relaxed font-sans shadow-inner">
          {response.answer}
        </div>
      </div>
    </div>
  );
};

