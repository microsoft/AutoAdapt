// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


import { FC, useState, useEffect } from 'react'

const DarkModeToggle: FC = () => {
  const [darkMode, setDarkMode] = useState(false)

  useEffect(() => {
    // Check if user has a preference in localStorage
    const savedMode = localStorage.getItem('darkMode')
    const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches

    if (savedMode !== null) {
      setDarkMode(savedMode === 'true')
    } else {
      setDarkMode(prefersDark)
    }
  }, [])

  useEffect(() => {
    // Apply dark mode class to document
    if (darkMode) {
      document.documentElement.classList.add('dark')
    } else {
      document.documentElement.classList.remove('dark')
    }
    
    // Save preference to localStorage
    localStorage.setItem('darkMode', darkMode.toString())
  }, [darkMode])

  const toggleDarkMode = () => {
    setDarkMode(!darkMode)
  }

  return (
    <button
      onClick={toggleDarkMode}
      className="fixed top-1 right-3 p-1.5 rounded-lg bg-white/10 dark:bg-black/10 backdrop-blur-sm border border-white/20 dark:border-black/20 hover:bg-white/20 dark:hover:bg-black/20 transition-all duration-300 z-50"
      aria-label="Toggle dark mode"
    >
      <span className="material-symbols-outlined text-lg text-slate-700 dark:text-slate-300">
        {darkMode ? 'light_mode' : 'dark_mode'}
      </span>
    </button>
  )
}

export default DarkModeToggle
