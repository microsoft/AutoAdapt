// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


// Production environment configuration
export const PRODUCTION_CONFIG = {
  DEBUG: false,
  LOG_LEVEL: 'error',
  API_TIMEOUT: 30000,
  WEBSOCKET_HEARTBEAT_INTERVAL: 20000,
  MAX_RECONNECT_ATTEMPTS: 3,
  BUILD_VERSION: '1.0.0'
}

// Development environment configuration
export const DEVELOPMENT_CONFIG = {
  DEBUG: true,
  LOG_LEVEL: 'debug',
  API_TIMEOUT: 30000,
  WEBSOCKET_HEARTBEAT_INTERVAL: 20000,
  MAX_RECONNECT_ATTEMPTS: 5,
  BUILD_VERSION: '1.0.0-dev'
}

// Current configuration based on environment
export const CONFIG = import.meta.env.PROD 
  ? PRODUCTION_CONFIG 
  : DEVELOPMENT_CONFIG