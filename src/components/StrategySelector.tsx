import React from 'react';
import { Layers, AlignLeft, Cpu, Tag, Sparkles, Compass } from 'lucide-react';

interface StrategySelectorProps {
  selectedStrategy: string;
  setSelectedStrategy: (strategy: string) => void;
}

const STRATEGIES = [
  {
    id: 'sentence',
    name: 'Sentence-Aware',
    icon: AlignLeft,
    desc: 'Splits on natural punctuation while respecting token limits',
    badge: 'Recommended'
  },
  {
    id: 'fixed',
    name: 'Fixed-Size',
    icon: Layers,
    desc: 'Configurable token chunk size & overlap window',
    badge: 'Fast'
  },
  {
    id: 'semantic',
    name: 'Semantic',
    icon: Cpu,
    desc: 'Groups related sentences using term co-occurrence similarity',
    badge: 'Contextual'
  },
  {
    id: 'metadata',
    name: 'Metadata-Aware',
    icon: Tag,
    desc: 'Preserves titles, doc IDs, language, and structured attributes',
    badge: 'Rich'
  }
];

export const StrategySelector: React.FC<StrategySelectorProps> = ({
  selectedStrategy,
  setSelectedStrategy,
}) => {
  return (
    <div className="bg-[#042e22] border-2 border-[#0d5c45] rounded-xl p-5 mb-8 shadow-[4px_4px_0px_#021a12]">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 mb-4">
        <div>
          <h3 className="text-base font-black font-serif-editorial text-[#ffd000] flex items-center gap-2">
            <Compass className="w-5 h-5 text-[#ff007a]" />
            <span>CHUNK INDEXING STRATEGY</span>
          </h3>
          <p className="text-xs text-[#f8f5ec]/80 font-sans">
            Compare multi-strategy chunk indexing live on query latency and grounding scores.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
        {STRATEGIES.map((s) => {
          const Icon = s.icon;
          const isSelected = selectedStrategy === s.id;
          return (
            <button
              key={s.id}
              onClick={() => setSelectedStrategy(s.id)}
              className={`flex flex-col text-left p-4 rounded-lg border-2 transition-all ${
                isSelected
                  ? 'bg-[#ffd000] text-[#022218] border-[#022218] shadow-[3px_3px_0px_#ff007a]'
                  : 'bg-[#022218] text-[#f8f5ec] border-[#0d5c45] hover:border-[#ffd000]'
              }`}
            >
              <div className="flex items-center justify-between mb-2">
                <div className={`p-2 rounded ${isSelected ? 'bg-[#022218] text-[#ffd000]' : 'bg-[#042e22] text-[#ffd000]'}`}>
                  <Icon className="w-4 h-4" />
                </div>
                <span className={`text-[10px] uppercase font-black font-mono tracking-wider px-2 py-0.5 rounded ${
                  isSelected ? 'bg-[#ff007a] text-white' : 'bg-[#042e22] text-[#ffd000] border border-[#0d5c45]'
                }`}>
                  {s.badge}
                </span>
              </div>
              <h4 className={`text-sm font-black font-serif-editorial mb-1 ${isSelected ? 'text-[#022218]' : 'text-[#ffd000]'}`}>
                {s.name}
              </h4>
              <p className={`text-xs leading-snug ${isSelected ? 'text-[#022218]/90 font-medium' : 'text-[#f8f5ec]/70'}`}>
                {s.desc}
              </p>
            </button>
          );
        })}
      </div>
    </div>
  );
};

