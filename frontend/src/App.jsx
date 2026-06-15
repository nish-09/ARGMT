import React from 'react';
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import Layout from './components/Layout';
import Dashboard from './pages/Dashboard';
import Chat from './pages/Chat';
import MemoryStore from './pages/MemoryStore';
import MemorySearch from './pages/MemorySearch';

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Layout />}>
          <Route index element={<Dashboard />} />
          <Route path="chat" element={<Chat />} />
          <Route path="store" element={<MemoryStore />} />
          <Route path="search" element={<MemorySearch />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}

export default App;
