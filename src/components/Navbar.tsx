import React from 'react';
import { Mic, BarChart2, Database, Zap, ShieldCheck, Sun, Palmtree } from 'lucide-react';
import { HealthInfo } from '../types';

interface NavbarProps {
  activeTab: 'search' | 'benchmark' | 'dataset';
  setActiveTab: (tab: 'search' | 'benchmark' | 'dataset') => void;
  health: HealthInfo | null;
}

export const Navbar: React.FC<NavbarProps> = ({ activeTab, setActiveTab, health }) => {
  return (
    <header className="sticky top-0 z-50 bg-[#022218]/95 backdrop-blur-md border-b-2 border-[#ffd000] text-[#f8f5ec] px-4 lg:px-8 py-3.5 shadow-xl">
      <div className="max-w-7xl mx-auto flex flex-col md:flex-row md:items-center justify-between gap-4">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="w-11 h-11 rounded-lg bg-[#ffd000] text-[#022218] p-1 flex items-center justify-center font-bold border-2 border-[#022218] shadow-[2px_2px_0px_#ff007a]">
            <Palmtree className="w-6 h-6 text-[#022218]" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-xl sm:text-2xl font-black font-serif-editorial tracking-wide text-[#ffd000] flex items-center gap-2">
                RAG IN GOA
                <span className="text-[10px] font-mono font-extrabold px-2 py-0.5 bg-[#ff007a] text-white border border-[#022218] shadow-[2px_2px_0px_#ffd000] uppercase tracking-wider rounded-sm">
                  2026 EDITION
                </span>
              </h1>
            </div>
            <p className="text-[11px] text-[#f8f5ec]/80 font-mono tracking-tight flex items-center gap-1.5">
              <span>Voice RAG Knowledge Engine</span>
              <span>•</span>
              <span className="text-[#ffd000]">MSMARCO-XI</span>
            </p>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="flex items-center gap-1 bg-[#042e22] p-1.5 rounded-lg border-2 border-[#0d5c45] shadow-[3px_3px_0px_#021a12]">
          <button
            onClick={() => setActiveTab('search')}
            className={`flex items-center gap-2 px-4 py-2 rounded text-xs font-bold transition-all uppercase tracking-wider ${
              activeTab === 'search'
                ? 'bg-[#ffd000] text-[#022218] border border-[#022218] shadow-[2px_2px_0px_#ff007a]'
                : 'text-[#f8f5ec]/80 hover:text-white hover:bg-[#053325]'
            }`}
          >
            <Mic className="w-3.5 h-3.5" />
            <span>Voice RAG</span>
          </button>

          <button
            onClick={() => setActiveTab('benchmark')}
            className={`flex items-center gap-2 px-4 py-2 rounded text-xs font-bold transition-all uppercase tracking-wider ${
              activeTab === 'benchmark'
                ? 'bg-[#ffd000] text-[#022218] border border-[#022218] shadow-[2px_2px_0px_#ff007a]'
                : 'text-[#f8f5ec]/80 hover:text-white hover:bg-[#053325]'
            }`}
          >
            <BarChart2 className="w-3.5 h-3.5" />
            <span>Benchmark & P50/P100</span>
          </button>

          <button
            onClick={() => setActiveTab('dataset')}
            className={`flex items-center gap-2 px-4 py-2 rounded text-xs font-bold transition-all uppercase tracking-wider ${
              activeTab === 'dataset'
                ? 'bg-[#ffd000] text-[#022218] border border-[#022218] shadow-[2px_2px_0px_#ff007a]'
                : 'text-[#f8f5ec]/80 hover:text-white hover:bg-[#053325]'
            }`}
          >
            <Database className="w-3.5 h-3.5" />
            <span>Dataset Explorer</span>
          </button>
        </nav>

        {/* Live System Badges */}
        <div className="hidden lg:flex items-center gap-3 text-xs">
          <div className="flex items-center gap-1.5 px-3 py-1 rounded bg-[#ffd000]/10 border border-[#ffd000]/40 text-[#ffd000] font-mono text-[11px]">
            <span className="w-2 h-2 rounded-full bg-[#ffd000] animate-ping"></span>
            <span>{health ? `${health.dataset_chunks_indexed} Chunks Ready` : 'Index Ready'}</span>
          </div>

          <div className="flex items-center gap-1.5 px-3 py-1 rounded bg-[#ff007a]/10 border border-[#ff007a]/40 text-[#ff007a] font-mono text-[11px]">
            <ShieldCheck className="w-3.5 h-3.5 text-[#ff007a]" />
            <span>Gemini + Sarvam</span>
          </div>
        </div>
      </div>
    </header>
  );
};

