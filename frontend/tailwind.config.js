/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        background: '#0a0a0a',
        surface: '#121212',
        surfaceHover: '#1e1e1e',
        primary: '#6366f1', // Indigo 500
        primaryHover: '#4f46e5', // Indigo 600
        text: '#f3f4f6', // Gray 100
        textMuted: '#9ca3af', // Gray 400
        border: '#27272a', // Zinc 800
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      }
    },
  },
  plugins: [],
}
