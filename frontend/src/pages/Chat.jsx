import React, { useState, useRef, useEffect } from 'react';
import { chat } from '../api/client';
import { Send, Bot, User, Loader2, Info } from 'lucide-react';
import { clsx } from 'clsx';

export default function Chat() {
  const [messages, setMessages] = useState([
    { role: 'assistant', content: 'Hello! I am LocalMemoryAI. How can I help you today?' }
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [sessionId] = useState(`sess-${Math.random().toString(36).substr(2, 9)}`);
  
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!input.trim() || isLoading) return;

    const userMsg = input.trim();
    setInput('');
    setMessages(prev => [...prev, { role: 'user', content: userMsg }]);
    setIsLoading(true);
    try {
      const response = await chat(sessionId, userMsg);
      setMessages(prev => [...prev, { 
        role: 'assistant', 
        content: response.answer,
        diagnostics: {
          routing_decision: response.retrieval_result?.diagnostics?.routing || response.processed_query?.intent || 'N/A',
          total_latency_ms: response.total_latency_ms || 0,
          llm_engine: response.llm_response?.model_used || 'N/A'
        },
        sources: response.retrieval_result?.chunks?.map(chunk => ({
          source: chunk.memory_source,
          similarity: chunk.score
        })) || []
      }]);
    } catch (error) {
      setMessages(prev => [...prev, { 
        role: 'assistant', 
        content: 'Sorry, I encountered an error communicating with the backend.',
        isError: true 
      }]);
      console.error(error);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="flex flex-col h-full bg-background relative">
      <header className="p-4 border-b border-border bg-surface/80 backdrop-blur-sm absolute top-0 left-0 right-0 z-10">
        <h2 className="text-xl font-semibold text-text flex items-center gap-2">
          <Bot className="w-6 h-6 text-primary" />
          AI Chat
          <span className="text-xs font-normal text-textMuted ml-2 bg-surfaceHover px-2 py-1 rounded-full">Session: {sessionId}</span>
        </h2>
      </header>

      <div className="flex-1 overflow-y-auto p-4 pt-24 pb-24 space-y-6">
        {messages.map((msg, idx) => (
          <div key={idx} className={clsx(
            "flex w-full",
            msg.role === 'user' ? "justify-end" : "justify-start"
          )}>
            <div className={clsx(
              "max-w-[80%] rounded-2xl p-4 flex gap-4",
              msg.role === 'user' 
                ? "bg-primary text-white rounded-br-none shadow-md shadow-primary/20" 
                : "bg-surface border border-border text-text rounded-bl-none shadow-sm"
            )}>
              {msg.role === 'assistant' && (
                <div className="flex-shrink-0 mt-1">
                  <div className="w-8 h-8 bg-primary/20 rounded-full flex items-center justify-center border border-primary/30">
                    <Bot className="w-5 h-5 text-primary" />
                  </div>
                </div>
              )}
              
              <div className="flex-1 space-y-2">
                <p className="leading-relaxed whitespace-pre-wrap text-sm md:text-base">
                  {msg.content}
                </p>
                
                {msg.diagnostics && (
                  <div className="mt-4 pt-4 border-t border-border/50">
                    <details className="text-xs text-textMuted cursor-pointer group">
                      <summary className="flex items-center gap-1 hover:text-primary transition-colors">
                        <Info className="w-3 h-3" /> System Diagnostics
                      </summary>
                      <div className="mt-2 p-3 bg-background rounded-md border border-border space-y-1">
                        <p><span className="font-semibold text-text">Routing:</span> {msg.diagnostics.routing_decision}</p>
                        <p><span className="font-semibold text-text">Latency:</span> {msg.diagnostics.total_latency_ms.toFixed(2)} ms</p>
                        <p><span className="font-semibold text-text">LLM Engine:</span> {msg.diagnostics.llm_engine}</p>
                        {msg.sources && msg.sources.length > 0 && (
                          <div className="mt-2">
                            <span className="font-semibold text-text">Sources utilized:</span>
                            <ul className="list-disc pl-4 mt-1 space-y-1">
                              {msg.sources.map((src, i) => (
                                <li key={i}>{src.source} (Sim: {src.similarity?.toFixed(3) || 'N/A'})</li>
                              ))}
                            </ul>
                          </div>
                        )}
                      </div>
                    </details>
                  </div>
                )}
              </div>
            </div>
          </div>
        ))}
        {isLoading && (
          <div className="flex w-full justify-start">
            <div className="bg-surface border border-border rounded-2xl rounded-bl-none p-4 flex items-center gap-3">
              <div className="w-8 h-8 bg-primary/20 rounded-full flex items-center justify-center border border-primary/30">
                <Bot className="w-5 h-5 text-primary" />
              </div>
              <div className="flex gap-1 items-center">
                <span className="w-2 h-2 rounded-full bg-textMuted animate-bounce" style={{ animationDelay: '0ms' }} />
                <span className="w-2 h-2 rounded-full bg-textMuted animate-bounce" style={{ animationDelay: '150ms' }} />
                <span className="w-2 h-2 rounded-full bg-textMuted animate-bounce" style={{ animationDelay: '300ms' }} />
              </div>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      <div className="absolute bottom-0 left-0 right-0 p-4 bg-gradient-to-t from-background via-background to-transparent">
        <form onSubmit={handleSubmit} className="max-w-4xl mx-auto flex gap-3 relative">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask LocalMemoryAI anything..."
            className="input-field py-4 pr-14 shadow-lg shadow-black/20 text-base"
            disabled={isLoading}
          />
          <button 
            type="submit" 
            disabled={isLoading || !input.trim()}
            className="absolute right-2 top-1/2 -translate-y-1/2 p-2 bg-primary hover:bg-primaryHover text-white rounded-md disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            {isLoading ? <Loader2 className="w-5 h-5 animate-spin" /> : <Send className="w-5 h-5" />}
          </button>
        </form>
      </div>
    </div>
  );
}
