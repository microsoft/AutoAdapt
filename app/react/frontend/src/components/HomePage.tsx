// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


import { FC } from 'react'
import ConnectionStatus from './ConnectionStatus'

interface HomePageProps {
  onNavigateToNewInstance: () => void
  onNavigateToViewStatus: () => void
}

const HomePage: FC<HomePageProps> = ({ onNavigateToNewInstance, onNavigateToViewStatus }) => {
  return (
    <main className="relative min-h-screen flex flex-col items-center justify-center isolate overflow-hidden">
      {/* Background gradient */}
      <div className="absolute inset-0 bg-gradient-to-br from-primary/10 via-transparent to-primary/10 dark:from-primary/20 dark:via-transparent dark:to-primary/20 -z-10"></div>
      
      {/* Connection Status */}
      <ConnectionStatus className="absolute top-3 right-12" />
      
      <div className="w-full max-w-4xl px-3 md:px-5 text-center">
        <h1 className="text-3xl md:text-4xl font-black text-slate-900 dark:text-white">
          Welcome to <span className="text-primary">AutoAdapt</span>
        </h1>
        
        <p className="mt-4 max-w-2xl mx-auto text-sm text-slate-600 dark:text-slate-300">
          The end-to-end automation tool for domain adaptation tasks. Simplify adapting your machine learning models to new domains, ensuring efficient and accurate performance with ease.
        </p>
        
        <div className="mt-6 flex flex-col sm:flex-row items-center justify-center gap-3">
          <button 
            onClick={onNavigateToNewInstance}
            className="w-full sm:w-auto flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-primary text-white font-bold text-sm shadow-lg hover:bg-opacity-90 transition-all duration-300"
          >
            <span className="material-symbols-outlined text-lg">add_circle</span>
            <span>Create New Instance</span>
          </button>

          <button
            onClick={onNavigateToViewStatus}
            className="w-full sm:w-auto flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-gray-900 text-white font-bold text-sm shadow-lg hover:bg-gray-800 transition-all duration-300 dark:bg-gray-100 dark:text-gray-900 dark:hover:bg-white"
          >
            <span className="material-symbols-outlined text-lg">insights</span>
            <span>View Stats</span>
          </button>
        </div>
      </div>
    </main>
  )
}

export default HomePage
