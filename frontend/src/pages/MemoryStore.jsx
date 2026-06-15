import React, { useState } from 'react';
import { storeMemory } from '../api/client';
import { Database, UploadCloud, CheckCircle2, AlertCircle } from 'lucide-react';

export default function MemoryStore() {
  const [content, setContent] = useState('');
  const [memoryType, setMemoryType] = useState('user_fact');
  const [source, setSource] = useState('manual_entry');
  const [status, setStatus] = useState(null); // 'idle', 'loading', 'success', 'error'
  const [message, setMessage] = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!content.trim()) return;

    setStatus('loading');
    try {
      const response = await storeMemory(content, memoryType, source);
      setStatus('success');
      setMessage(`Successfully stored document. ID: ${response.document_id}`);
      setContent('');
    } catch (error) {
      setStatus('error');
      setMessage(error.response?.data?.detail || 'Failed to store memory.');
    }
  };

  const memoryTypes = [
    { value: 'user_fact', label: 'User Fact' },
    { value: 'project_info', label: 'Project Info' },
    { value: 'document_chunk', label: 'Document/Knowledge' },
    { value: 'general', label: 'General Information' },
  ];

  return (
    <div className="flex-1 overflow-y-auto p-8">
      <header className="mb-8 max-w-3xl">
        <h2 className="text-3xl font-bold text-text tracking-tight mb-2 flex items-center gap-3">
          <UploadCloud className="w-8 h-8 text-primary" />
          Store Memory
        </h2>
        <p className="text-textMuted">Add new facts or documents into the long-term ChromaDB storage for the AI to retrieve later.</p>
      </header>

      <form onSubmit={handleSubmit} className="card max-w-3xl space-y-6">
        <div>
          <label className="block text-sm font-medium text-text mb-2">Memory Content</label>
          <textarea
            value={content}
            onChange={(e) => setContent(e.target.value)}
            className="input-field min-h-[150px] resize-y"
            placeholder="E.g., Alice is the project lead for Project Phoenix..."
            required
          />
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div>
            <label className="block text-sm font-medium text-text mb-2">Memory Type</label>
            <select
              value={memoryType}
              onChange={(e) => setMemoryType(e.target.value)}
              className="input-field appearance-none bg-surface"
            >
              {memoryTypes.map(type => (
                <option key={type.value} value={type.value}>{type.label}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-sm font-medium text-text mb-2">Source / Metadata</label>
            <input
              type="text"
              value={source}
              onChange={(e) => setSource(e.target.value)}
              className="input-field"
              placeholder="e.g. manual, api, website..."
            />
          </div>
        </div>

        {status === 'success' && (
          <div className="p-4 bg-green-500/10 border border-green-500/20 rounded-md flex items-start gap-3">
            <CheckCircle2 className="w-5 h-5 text-green-500 flex-shrink-0 mt-0.5" />
            <p className="text-sm text-green-400">{message}</p>
          </div>
        )}

        {status === 'error' && (
          <div className="p-4 bg-red-500/10 border border-red-500/20 rounded-md flex items-start gap-3">
            <AlertCircle className="w-5 h-5 text-red-500 flex-shrink-0 mt-0.5" />
            <p className="text-sm text-red-400">{message}</p>
          </div>
        )}

        <div className="pt-4 border-t border-border flex justify-end">
          <button 
            type="submit" 
            disabled={status === 'loading'}
            className="btn-primary w-full md:w-auto min-w-[150px]"
          >
            {status === 'loading' ? (
              <><span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin mr-2" /> Saving...</>
            ) : (
              <><Database className="w-4 h-4 mr-2" /> Store Memory</>
            )}
          </button>
        </div>
      </form>
    </div>
  );
}
