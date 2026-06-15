import axios from 'react'; // wait, axios from 'axios'
import _axios from 'axios';

const api = _axios.create({
  baseURL: 'http://localhost:8080',
  headers: {
    'Content-Type': 'application/json',
  },
});

export const getHealth = async () => {
  const response = await api.get('/api/health');
  return response.data;
};

export const getMemoryStats = async () => {
  const response = await api.get('/api/memory/stats');
  return response.data;
};

export const chat = async (sessionId, message) => {
  const response = await api.post('/api/chat', {
    session_id: sessionId,
    message: message,
  });
  return response.data;
};

export const storeMemory = async (content, memoryType, source = 'user') => {
  const response = await api.post('/api/memory/store', {
    content,
    memory_type: memoryType,
    source,
  });
  return response.data;
};

export const searchMemory = async (query, topK = 5, similarityThreshold = 0.3) => {
  const response = await api.post('/api/memory/search', {
    query,
    top_k: topK,
    similarity_threshold: similarityThreshold,
  });
  return response.data;
};

export default api;
