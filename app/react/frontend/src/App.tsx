// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


import { useEffect, useState } from 'react'
import HomePage from './components/HomePage'
import NewInstancePage from './components/NewInstancePage'
import PlanPage from './components/PlanPage'
import PipelinePage from './components/PipelinePage'
import ViewStatusPage from './components/ViewStatusPage'
import DarkModeToggle from './components/DarkModeToggle'
import { ToastProvider } from './components/Toast'
import { WebSocketProvider } from './context/WebSocketContext'

type PageType = 'home' | 'new-instance' | 'plan' | 'pipeline' | 'view-status'

function App() {
  const [currentPage, setCurrentPage] = useState<PageType>('home')
  const [projectName, setProjectName] = useState<string>('')
  const [pipelineName, setPipelineName] = useState<string>('Pipeline')

  // Parse URL on mount and update
  useEffect(() => {
    const handleLocationChange = () => {
      const path = window.location.pathname
      const hash = window.location.hash

      const trimmedPath = path.replace(/^\/+/, '')
      const trimmedHash = hash.replace(/^#+/, '')

      const normalizedPath = trimmedPath.toLowerCase()
      const normalizedHash = trimmedHash.toLowerCase()
      const normalizedFull = normalizedHash || normalizedPath
      const rawFull = trimmedHash || trimmedPath

      if (normalizedFull === '' || normalizedFull === '/') {
        setCurrentPage('home')
      } else if (normalizedFull.startsWith('newinstance')) {
        setCurrentPage('new-instance')
      } else if (normalizedFull.startsWith('plan/')) {
        const projectParam = decodeURIComponent(rawFull.substring('plan/'.length))
        setProjectName(projectParam)
        setCurrentPage('plan')
      } else if (normalizedFull.startsWith('pipeline/')) {
        const pipelineParam = decodeURIComponent(rawFull.substring('pipeline/'.length))
        setPipelineName(pipelineParam)
        setCurrentPage('pipeline')
      } else if (normalizedFull.startsWith('view-stats')) {
        setCurrentPage('view-status')
      } else {
        setCurrentPage('home')
      }
    }

    handleLocationChange()
    window.addEventListener('popstate', handleLocationChange)

    return () => {
      window.removeEventListener('popstate', handleLocationChange)
    }
  }, [])

  const navigateToNewInstance = () => {
    window.history.pushState({}, '', '/newinstance')
    setCurrentPage('new-instance')
  }

  const navigateToHome = () => {
    window.history.pushState({}, '', '/')
    setCurrentPage('home')
  }

  const navigateToPlan = (name: string) => {
    setProjectName(name)
    window.history.pushState({}, '', `/plan/${encodeURIComponent(name)}`)
    setCurrentPage('plan')
  }

  const navigateToPipeline = (pipelineNameParam: string = 'View ') => {
    setPipelineName(pipelineNameParam)
    window.history.pushState({}, '', `/pipeline/${encodeURIComponent(pipelineNameParam)}`)
    setCurrentPage('pipeline')
  }

  const navigateToViewStatus = () => {
    window.history.pushState({}, '', '/view-stats')
    setCurrentPage('view-status')
  }

  const renderCurrentPage = () => {
    switch (currentPage) {
      case 'new-instance':
        return (
          <NewInstancePage 
            onNavigateHome={navigateToHome}
            onNavigateToPlan={navigateToPlan}
          />
        )
      case 'plan':
        return (
          <PlanPage 
            onNavigateHome={navigateToHome}
            onNavigateToNewInstance={navigateToNewInstance}
            onNavigateToPipeline={navigateToPipeline}
            projectName={projectName}
          />
        )
      case 'pipeline':
        return (
          <PipelinePage 
            onNavigateHome={navigateToHome}
            onNavigateToNewInstance={navigateToNewInstance}
            pipelineName={pipelineName}
          />
        )
      case 'view-status':
        return (
          <ViewStatusPage onNavigateHome={navigateToHome} />
        )
      case 'home':
      default:
        return (
          <HomePage 
            onNavigateToNewInstance={navigateToNewInstance}
            onNavigateToViewStatus={navigateToViewStatus}
          />
        )
    }
  }

  return (
    <WebSocketProvider>
      <ToastProvider>
        <div className="bg-background-light dark:bg-background-dark font-display text-slate-800 dark:text-slate-200">
          <DarkModeToggle />
          {renderCurrentPage()}
        </div>
      </ToastProvider>
    </WebSocketProvider>
  )
}

export default App
