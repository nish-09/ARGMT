import React, { useState } from 'react';
import { searchMemory } from '../api/client';
import { Search, Hash, Loader2 } from 'lucide-react';

export default function MemorySearch() {
  const [query, setQuery] = useState('');
  const [results, setResults] = useState([]);
  const [status, setStatus] = useState('idle'); // idle, loading, success, error
  const [topK, setTopK] = useState(5);
  const [threshold, setThreshold] = useState(0.3);
  const [errorMsg, setErrorMsg] = useState('');

  const handleSearch = async (e) => {
    e.preventDefault();
    if (!query.trim()) return;

    setStatus('loading');
    try {
      const response = await searchMemory(query, Number(topK), Number(threshold));
      setResults(response.results || []);
      setStatus('success');
    } catch (error) {
      setStatus('error');
      setErrorMsg(error.response?.data?.detail || 'Search failed');
    }
  };

  return (
    <div className="flex-1 overflow-y-auto p-8 flex flex-col">
      <header className="mb-8">
        <h2 className="text-3xl font-bold text-text tracking-tight mb-2 flex items-center gap-3">
          <Search className="w-8 h-8 text-primary" />
          Memory Search
        </h2>
        <p className="text-textMuted">Query the vector database directly without invoking the LLM.</p>
      </header>

      <form onSubmit={handleSearch} className="card mb-8">
        <div className="flex gap-4">
          <div className="flex-1">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search semantics... e.g., 'Who leads Project Phoenix?'"
              className="input-field text-lg py-3"
            />
          </div>
          <button 
            type="submit" 
            disabled={status === 'loading'}
            className="btn-primary min-w-[120px]"
          >
            {status === 'loading' ? <Loader2 className="w-5 h-5 animate-spin" /> : 'Search'}
          </button>
        </div>
        
        <div className="flex gap-6 mt-6 pt-6 border-t border-border">
          <div className="flex items-center gap-3">
            <label className="text-sm font-medium text-textMuted">Top K:</label>
            <input 
              type="number" 
              value={topK} 
              onChange={(e) => setTopK(e.target.value)}
              className="input-field w-24 py-1"
              min="1" max="20"
            />
          </div>
          <div className="flex items-center gap-3">
            <label className="text-sm font-medium text-textMuted">Similarity Threshold:</label>
            <input 
              type="number" 
              step="0.1"
              value={threshold} 
              onChange={(e) => setThreshold(e.target.value)}
              className="input-field w-24 py-1"
              min="0" max="1"
            />
          </div>
        </div>
      </form>

      {status === 'error' && (
        <div className="p-4 bg-red-500/10 border border-red-500/20 rounded-md mb-8 text-red-400 text-sm">
          {errorMsg}
        </div>
      )}

      {status === 'success' && (
        <div className="space-y-4">
          <h3 className="font-semibold text-text mb-4 text-lg">Found {results.length} results</h3>
          {results.length === 0 ? (
            <div className="p-8 text-center text-textMuted bg-surface/50 rounded-lg border border-border border-dashed">
              No matching memories found for this query above the similarity threshold.
            </div>
          ) : (
            results.map((result, idx) => (
              <div key={result.id || idx} className="card hover:border-primary/50 transition-colors">
                <div className="flex justify-between items-start mb-3">
                  <div className="flex items-center gap-2">
                    <span className="bg-surfaceHover text-textMuted text-xs px-2 py-1 rounded-md capitalize">
                      {result.metadata?.memory_type || 'Unknown'}
                    </span>
                    <span className="text-xs text-textMuted font-mono">ID: {result.id?.substring(0, 8)}...</span>
                  </div>
                  <div className="flex items-center gap-1.5 text-xs font-medium text-primary bg-primary/10 px-2 py-1 rounded-full">
                    <Hash className="w-3 h-3" /> 
                    Sim: {result.similarity?.toFixed(4)}
                  </div>
                </div>
                <p className="text-text leading-relaxed whitespace-pre-wrap">{result.content}</p>
                {result.metadata?.source && (
                  <div className="mt-4 pt-3 border-t border-border/50 text-xs text-textMuted flex gap-2">
                    <span className="font-semibold">Source:</span> {result.metadata.source}
                  </div>
                )}
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}
