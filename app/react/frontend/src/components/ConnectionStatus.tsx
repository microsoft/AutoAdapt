// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


import { FC } from 'react'
import { useWebSocketContext } from '../context/WebSocketContext'

interface ConnectionStatusProps {
  className?: string
}

const ConnectionStatus: FC<ConnectionStatusProps> = ({ className = '' }) => {
  const { connectionStatus, reconnect } = useWebSocketContext()

  const getConnectionStatusColor = (status: string) => {
    switch (status) {
      case 'connected': return 'text-green-500'
      case 'connecting': return 'text-yellow-500'
      case 'disconnected': return 'text-red-500'
      default: return 'text-gray-500'
    }
  }

  const getConnectionStatusText = (status: string) => {
    switch (status) {
      case 'connected': return 'Connected'
      case 'connecting': return 'Connecting...'
      case 'disconnected': return 'Disconnected'
      default: return 'Unknown'
    }
  }

  const getConnectionDotColor = (status: string) => {
    switch (status) {
      case 'connected': return 'bg-green-500'
      case 'connecting': return 'bg-yellow-500'
      case 'disconnected': return 'bg-red-500'
      default: return 'bg-gray-500'
    }
  }

  return (
    <div className={`flex items-center gap-2 px-3 py-1 bg-white/80 dark:bg-gray-800/80 backdrop-blur-sm rounded-full text-xs ${className}`}>
      <div className={`w-2 h-2 rounded-full ${getConnectionDotColor(connectionStatus)} ${connectionStatus === 'connecting' ? 'animate-pulse' : ''}`}></div>
      <span className={getConnectionStatusColor(connectionStatus)}>
        {getConnectionStatusText(connectionStatus)}
      </span>
      {(connectionStatus === 'disconnected' || connectionStatus === 'connecting') && (
        <button
          onClick={reconnect}
          disabled={connectionStatus === 'connecting'}
          className="ml-2 px-2 py-1 bg-blue-500 hover:bg-blue-600 disabled:bg-gray-400 disabled:cursor-not-allowed text-white rounded-md text-xs transition-colors"
          title={connectionStatus === 'connecting' ? 'Connecting...' : 'Connect to WebSocket'}
        >
          {connectionStatus === 'connecting' ? 'Connecting...' : 'Connect'}
        </button>
      )}
    </div>
  )
}

export default ConnectionStatus