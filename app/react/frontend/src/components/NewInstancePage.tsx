// Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.


import React, { useState } from 'react'
import { useToast } from './Toast'
import ConnectionStatus from './ConnectionStatus'

interface FormData {
  projectName: string
  userTask: string
  additionalUserTask: string
  userPreference: string
  trainDataset: File | null
  testDataset: File | null
  trainDatasetName: string
  testDatasetName: string
  acgGraph: File | null
  acgGraphName: string
  testRatio: string
  validationRatio: string
  inputColumn: string
  responseColumn: string
  rejectedColumn: string
  datasetFormat: string
  nTrials: string
  coresetTrainRatio: string
  coresetValRatio: string
  hpoMetric: string
  llmEvalSystemPrompt: string
  roundDebate: string
  // RAG Data fields
  ragDocumentsFile: File | null
  ragDocumentsFileName: string
  ragDocumentsColumn: string
  ragTestDatasetFile: File | null
  ragTestDatasetFileName: string
  ragTestInputColumn: string
  ragTestOutputColumn: string
  ragTestDatasetFormat: string
  ragCollectionName: string
  ragChromaDbPath: string
}

interface NewInstancePageProps {
  onNavigateHome: () => void
  onNavigateToPlan: (projectName: string) => void
}

interface ConfirmationModalProps {
  isOpen: boolean
  projectName: string
  onConfirm: () => Promise<void>
  onCancel: () => void
  isLoading: boolean
}

const ConfirmationModal: React.FC<ConfirmationModalProps> = ({ isOpen, projectName, onConfirm, onCancel, isLoading }) => {
  if (!isOpen) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 backdrop-blur-sm">
      <div className="bg-white dark:bg-gray-800 rounded-md shadow-2xl max-w-md w-full mx-4 border border-gray-200 dark:border-gray-700">
        {/* Header */}
        <div className="bg-gradient-to-r from-primary to-primary/80 px-4 py-3 flex items-center gap-2">
          <svg className="w-4 h-4 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
          </svg>
          <h2 className="text-sm font-bold text-white">Confirm Configuration</h2>
        </div>

        {/* Body */}
        <div className="px-4 py-3">
          <p className="text-xs text-gray-700 dark:text-gray-300 mb-3">
            You are about to save the configuration for:
          </p>
          <div className="bg-gradient-to-br from-primary/10 to-primary/5 dark:from-primary/20 dark:to-primary/10 border border-primary/30 dark:border-primary/40 rounded-md p-2 mb-3">
            <p className="text-xs font-semibold text-primary dark:text-primary/80 break-words">
              {projectName}
            </p>
          </div>
          <p className="text-[10px] text-gray-600 dark:text-gray-400 mb-4">
            Once confirmed, the configuration will be saved and the plan generation process will begin. This may take a few moments.
          </p>
        </div>

        {/* Footer */}
        <div className="bg-gray-50 dark:bg-gray-700/30 px-4 py-3 flex gap-2 justify-end border-t border-gray-200 dark:border-gray-700">
          <button
            onClick={onCancel}
            disabled={isLoading}
            className="px-3 py-1.5 text-xs font-semibold text-gray-700 dark:text-gray-300 hover:bg-gray-100 dark:hover:bg-gray-700 rounded-md transition-all duration-200 disabled:opacity-50 disabled:cursor-not-allowed border border-gray-300 dark:border-gray-600"
          >
            Cancel
          </button>
          <button
            onClick={onConfirm}
            disabled={isLoading}
            className={`px-3 py-1.5 text-xs font-semibold rounded-md flex items-center gap-1.5 transition-all duration-200 ${
              isLoading
                ? 'bg-gray-400 text-white cursor-not-allowed'
                : 'bg-primary text-white hover:bg-primary/90 hover:shadow-lg'
            }`}
          >
            {isLoading ? (
              <>
                <div className="animate-spin h-3 w-3 border-2 border-white border-t-transparent rounded-full"></div>
                <span>Generating Plan...</span>
              </>
            ) : (
              <>
                <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
                </svg>
                <span>Generate Plan</span>
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  )
}

const NewInstancePage: React.FC<NewInstancePageProps> = ({ onNavigateHome, onNavigateToPlan }) => {
  const { addToast } = useToast()
  const [formData, setFormData] = useState<FormData>({
    projectName: '',
    userTask: '',
    additionalUserTask: '',
    userPreference: '',
    trainDataset: null,
    testDataset: null,
    trainDatasetName: '',
    testDatasetName: '',
    acgGraph: null,
    acgGraphName: '',
    testRatio: '0.2',
    validationRatio: '0.1',
    inputColumn: '',
    responseColumn: '',
    rejectedColumn: '',
    datasetFormat: 'csv',
    nTrials: '2',
    coresetTrainRatio: '0.01',
    coresetValRatio: '0.01',
    hpoMetric: 'bleu',
    llmEvalSystemPrompt: '',
    roundDebate: '1',
    // RAG Data defaults
    ragDocumentsFile: null,
    ragDocumentsFileName: '',
    ragDocumentsColumn: '',
    ragTestDatasetFile: null,
    ragTestDatasetFileName: '',
    ragTestInputColumn: '',
    ragTestOutputColumn: '',
    ragTestDatasetFormat: 'csv',
    ragCollectionName: '',
    ragChromaDbPath: ''
  })

  const [isValidating, _setIsValidating] = useState(false)
  const [showConfirmationModal, setShowConfirmationModal] = useState(false)
  const [isProcessing, setIsProcessing] = useState(false)
  const [adaptationTechnique, setAdaptationTechnique] = useState<'sft' | 'dpo' | 'rag' | ''>('')
  const userTaskTextareaRef = React.useRef<HTMLTextAreaElement>(null)
  const userPreferenceTextareaRef = React.useRef<HTMLTextAreaElement>(null)
  const llmEvalSystemPromptRef = React.useRef<HTMLTextAreaElement>(null)

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement | HTMLSelectElement>) => {
    const { name, value } = e.target

    if (name === 'roundDebate') {
      const sanitized = value.replace(/[^0-9]/g, '')
      if (sanitized === '') {
        setFormData(prev => ({
          ...prev,
          roundDebate: ''
        }))
      } else {
        const numericValue = Math.min(5, parseInt(sanitized, 10))
        if (numericValue >= 1) {
          setFormData(prev => ({
            ...prev,
            roundDebate: String(numericValue)
          }))
        }
      }
      return
    }

    setFormData(prev => ({
      ...prev,
      [name]: value
    }))
    
    // Auto-resize textarea for additionalUserTask
    if (name === 'additionalUserTask' && userTaskTextareaRef.current) {
      userTaskTextareaRef.current.style.height = 'auto'
      userTaskTextareaRef.current.style.height = `${Math.min(userTaskTextareaRef.current.scrollHeight, 400)}px`
    }
    
    // Auto-resize textarea for userPreference
    if (name === 'userPreference' && userPreferenceTextareaRef.current) {
      userPreferenceTextareaRef.current.style.height = 'auto'
      userPreferenceTextareaRef.current.style.height = `${Math.min(userPreferenceTextareaRef.current.scrollHeight, 400)}px`
    }

    // Auto-resize textarea for llmEvalSystemPrompt
    if (name === 'llmEvalSystemPrompt' && llmEvalSystemPromptRef.current) {
      llmEvalSystemPromptRef.current.style.height = 'auto'
      llmEvalSystemPromptRef.current.style.height = `${Math.min(llmEvalSystemPromptRef.current.scrollHeight, 400)}px`
    }
  }

  const getDatasetFormat = (filename: string): string => {
    const ext = filename.split('.').pop()?.toLowerCase()
    if (ext === 'json') return 'json'
    if (ext === 'jsonl') return 'jsonl'
    if (ext === 'csv') return 'csv'
    if (ext === 'parquet') return 'parquet'
    if (ext === 'xlsx' || ext === 'xls') return 'csv' // Excel files will be converted to CSV
    return 'csv' // default to CSV
  }

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>, fileType: 'train' | 'test' | 'ACG' | 'ragDocuments' | 'ragTestDataset') => {
    const file = e.target.files?.[0]
    if (file) {
      if (fileType === 'train') {
        setFormData(prev => ({
          ...prev,
          trainDataset: file,
          trainDatasetName: file.name,
          datasetFormat: getDatasetFormat(file.name)
        }))
      } else if (fileType === 'test') {
        setFormData(prev => ({
          ...prev,
          testDataset: file,
          testDatasetName: file.name
        }))
      } else if (fileType === 'ACG') {
        setFormData(prev => ({
          ...prev,
          acgGraph: file,
          acgGraphName: file.name
        }))
      } else if (fileType === 'ragDocuments') {
        setFormData(prev => ({
          ...prev,
          ragDocumentsFile: file,
          ragDocumentsFileName: file.name
        }))
      } else if (fileType === 'ragTestDataset') {
        setFormData(prev => ({
          ...prev,
          ragTestDatasetFile: file,
          ragTestDatasetFileName: file.name
        }))
      }
      // Reset the input value so the same file can be re-uploaded if needed
      e.target.value = ''
    }
  }

  const handleClearFile = (fileType: 'train' | 'test' | 'ACG' | 'ragDocuments' | 'ragTestDataset') => {
    if (fileType === 'train') {
      setFormData(prev => ({
        ...prev,
        trainDataset: null,
        trainDatasetName: ''
      }))
    } else if (fileType === 'test') {
      setFormData(prev => ({
        ...prev,
        testDataset: null,
        testDatasetName: ''
      }))
    } else if (fileType === 'ACG') {
      setFormData(prev => ({
        ...prev,
        acgGraph: null,
        acgGraphName: ''
      }))
    } else if (fileType === 'ragDocuments') {
      setFormData(prev => ({
        ...prev,
        ragDocumentsFile: null,
        ragDocumentsFileName: ''
      }))
    } else if (fileType === 'ragTestDataset') {
      setFormData(prev => ({
        ...prev,
        ragTestDatasetFile: null,
        ragTestDatasetFileName: ''
      }))
    }
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    
    // Validate form
    const trimmedProjectName = formData.projectName.trim()

    if (!trimmedProjectName) {
      addToast('error', 'Please enter a project name')
      return
    }
    if (!formData.userTask.trim()) {
      addToast('error', 'Please enter a task description')
      return
    }
    if (!formData.additionalUserTask.trim()) {
      addToast('error', 'Please enter a detailed user task description')
      return
    }
    if (!adaptationTechnique) {
      addToast('error', 'Please select a domain adaptation technique')
      return
    }
    if (adaptationTechnique !== 'rag') {
      if (!formData.trainDataset) {
        addToast('error', 'Please upload a train dataset before saving the configuration')
        return
      }
      if (!formData.inputColumn.trim() || !formData.responseColumn.trim()) {
        addToast('error', 'Please enter both input and response column names')
        return
      }
      if (adaptationTechnique === 'dpo' && !formData.rejectedColumn.trim()) {
        addToast('error', 'Please enter the rejected column name for DPO')
        return
      }
    }
    if (adaptationTechnique === 'rag') {
      if (!formData.ragDocumentsFile) {
        addToast('error', 'Please upload a RAG documents file')
        return
      }
      if (!formData.ragTestDatasetFile) {
        addToast('error', 'Please upload a RAG test dataset')
        return
      }
      if (!formData.ragTestInputColumn.trim() || !formData.ragTestOutputColumn.trim()) {
        addToast('error', 'Please enter both test input and output column names for RAG')
        return
      }
    }

    if (!formData.coresetValRatio.trim()) {
      addToast('error', 'Please enter a coreset validation ratio')
      return
    }

    if (formData.hpoMetric === 'llm_as_judge' && !formData.llmEvalSystemPrompt.trim()) {
      addToast('error', 'Please enter the LLM Evaluation System Prompt when using "LLM as Judge" metric')
      return
    }

    const roundDebateValue = parseInt(formData.roundDebate, 10)
    if (!formData.roundDebate.trim() || Number.isNaN(roundDebateValue) || roundDebateValue < 1 || roundDebateValue > 5) {
      addToast('error', 'Round debate must be an integer between 1 and 5')
      return
    }

    setShowConfirmationModal(true)
  }

  const handleConfirmAndGeneratePlan = async () => {
    try {
      setIsProcessing(true)
      const trimmedProjectName = formData.projectName.trim()
      
      const datasetFormat = formData.datasetFormat || 'csv'
      
      const userPreferenceTemplate = `# User Preference Specification

<!--
This Markdown file stores user preferences in free-form natural language.

Guidelines:

## Training

<!-- Short training (e.g., 1–2 epochs) often results in underfitting. -->`

      const techniqueLabel = adaptationTechnique === 'sft' ? 'Supervised Fine-Tuning (SFT)' : adaptationTechnique === 'dpo' ? 'Direct Preference Optimization (DPO)' : 'Retrieval-Augmented Generation (RAG)'
      const techniquePreference = `\n\n## Domain Adaptation Technique\n- The chosen domain adaptation technique is: ${techniqueLabel}\n`
      const userPreferenceContent = formData.userPreference 
        ? `${userPreferenceTemplate}\n${formData.userPreference}${techniquePreference}`
        : `${userPreferenceTemplate}${techniquePreference}`
      
      const testDatasetName = formData.testDatasetName || formData.trainDatasetName || 'train_dataset.csv'
      
      const acgGraphName = formData.acgGraphName || ''

      const configData = {
        general: {
          project_path: `${trimmedProjectName}`,
          task_description: formData.userTask,
          domain: "general",
          workspace_path: '${general.project_path}/workspace',
          output_path: '${general.project_path}/outputs',
          logs_path: '${general.output_path}/logs',
          cache_path: '${general.output_path}/cache',
          debug: false,
          save_model: true,
          use_gpu: true,
          hf_access_key: import.meta.env.HF_ACCESS_TOKEN || '',
          acg_graph_path: acgGraphName ? `\${general.project_path}/data/${acgGraphName}` : '',
          adaptation_technique: adaptationTechnique
        },
        agent: {
          models_data_database_path: '${general.project_path}/../../../../data/models_data_database'
        },
        data: {
          dataset_name_or_path: adaptationTechnique === 'rag'
            ? (formData.ragTestDatasetFileName ? `\${general.project_path}/data/${formData.ragTestDatasetFileName}` : '')
            : `\${general.project_path}/data/${formData.trainDatasetName || 'train_dataset.csv'}`,
          test_dataset_name_or_path: `\${general.project_path}/data/${testDatasetName}`,
          dataset_format: adaptationTechnique === 'rag' ? (formData.ragTestDatasetFormat || 'csv') : datasetFormat,
          user_task: formData.additionalUserTask,
          user_preference_file: '${general.project_path}/conf/user_preference.md',
          dataset_train_split: "train",
          dataset_eval_split: "validation",
          dataset_test_split: "test",
          test_ratio: formData.testRatio.trim() === '' ? null : parseFloat(formData.testRatio),
          validation_ratio: parseFloat(formData.validationRatio),
          input_column: adaptationTechnique === 'rag' ? (formData.ragTestInputColumn || '') : formData.inputColumn,
          response_column: adaptationTechnique === 'rag' ? (formData.ragTestOutputColumn || '') : formData.responseColumn,
          ...(adaptationTechnique === 'dpo' ? { rejected_column: formData.rejectedColumn } : {}),
          eval_strategy: "no",
          seed: 42
        },
        llm: {
          api_type: "azure",
          managed_identity: "insert managed identity here if using Azure OpenAI with Managed Identity authentication",
          llm_api_base: "https://aiops-llm-eus.openai.azure.com/",
          llm_api_version: "2024-12-01-preview",
          deployment_name: "gpt-4.1-mini",
          model: "gpt-4.1-mini",
          reasoning_deployment_name: "o1",
          reasoning_model: "o1",
          embedding_api_base: "https://aiops-llm-eus.openai.azure.com/",
          embedding_api_version: "2024-12-01-preview",
          api_key: import.meta.env.API_KEY || '',
        },
        plan: {
          planning_strategy: "auto",
          round_debate: parseInt(formData.roundDebate || '1', 10)
        },
        hpo: {
          n_trials: parseInt(formData.nTrials),
          seed: 42,
          coreset_train_ratio: parseFloat(formData.coresetTrainRatio),
          coreset_val_ratio: parseFloat(formData.coresetValRatio),
          hpo_metric: formData.hpoMetric === 'llm_as_judge' ? 'llm_as_judge' : 'bleu',
          hpo_metric_desc: "higher the better",
          hpo_metric_column_name: formData.hpoMetric === 'llm_as_judge' ? "eval_llm_judge" : "eval_bleu",
          sampler: "llm_gp",
          min_exploration_before_gp: 3,
          coreset_selection_method: "random",
          model_topk: 1,
          use_default_params_to_bootstrap: true,
          ...(formData.hpoMetric === 'llm_as_judge' && { llm_eval_system_prompt: formData.llmEvalSystemPrompt })
        },
        evaluation: {
          enable: true,
          metrics: formData.hpoMetric === 'llm_as_judge' ? ["llm_as_judge"] : ["bleu"],
          use_llm: true,
          base_llm_comparison: false
        },
        serpapi: {
          api_key: import.meta.env.SERPAPI_KEY || ''
        },
        ...(adaptationTechnique === 'rag' ? {
          rag_data: {
            documents_path: `\${general.project_path}/data/${formData.ragDocumentsFileName}`,
            documents_column: formData.ragDocumentsColumn || '',
            test_dataset: formData.ragTestDatasetFileName
              ? `\${general.project_path}/data/${formData.ragTestDatasetFileName}`
              : '',
            test_input_column: formData.ragTestInputColumn || '',
            test_output_column: formData.ragTestOutputColumn || '',
            test_dataset_format: formData.ragTestDatasetFormat || 'csv',
            collection_name: formData.ragCollectionName || '',
            chroma_db_path: formData.ragChromaDbPath || `\${general.project_path}/data/chroma_db`
          }
        } : {})
      }
      
      try {
        const formDataToSend = new FormData()
        formDataToSend.append('config', JSON.stringify(configData))
        formDataToSend.append('user_preference_content', userPreferenceContent)
        
        if (adaptationTechnique !== 'rag') {
          if (formData.trainDataset) {
            formDataToSend.append('trainDataset', formData.trainDataset)
          } else {
            throw new Error('Train dataset is required')
          }

          if (formData.testDataset) {
            formDataToSend.append('testDataset', formData.testDataset)
          } else if (formData.trainDataset) {
            formDataToSend.append('testDataset', formData.trainDataset)
          }
        }
        
        if (formData.acgGraph) {
          formDataToSend.append('acgGraph', formData.acgGraph)
        }

        if (formData.ragDocumentsFile) {
          formDataToSend.append('ragDocumentsFile', formData.ragDocumentsFile)
        }

        if (formData.ragTestDatasetFile) {
          formDataToSend.append('ragTestDatasetFile', formData.ragTestDatasetFile)
        }
        
        const saveResponse = await fetch('/api/save_config', {
          method: 'POST',
          body: formDataToSend
        })
        
        if (!saveResponse.ok) {
          const errorText = await saveResponse.text()
          throw new Error(`Server error (${saveResponse.status}): ${errorText}`)
        }
        
        const saveResult = await saveResponse.json()
        
        if (!saveResult.success) {
          throw new Error(saveResult.error || 'Failed to save configuration')
        }

        // Now call the plan endpoint to start plan generation
        const planResponse = await fetch(`/api/plan/${encodeURIComponent(trimmedProjectName)}`, {
          method: 'GET',
          headers: {
            'Content-Type': 'application/json'
          }
        })

        if (!planResponse.ok) {
          const planErrorText = await planResponse.text()
          throw new Error(`Plan generation error (${planResponse.status}): ${planErrorText}`)
        }

        const planResult = await planResponse.json()
        
        if (!planResult.success) {
          throw new Error(planResult.error || 'Failed to start plan generation')
        }
        
        setShowConfirmationModal(false)
        onNavigateToPlan(trimmedProjectName || 'AutoAdapt Project')
        
      } catch (error) {
        let errorMessage = 'Unknown error'
        if (error instanceof Error) {
          if (error.name === 'AbortError') {
            errorMessage = 'Request timed out after 30 seconds. Please check if the backend server is running.'
          } else if (error.message.includes('fetch')) {
            errorMessage = 'Network error: Cannot connect to backend server. Please ensure the backend is running on port 5001.'
          } else {
            errorMessage = error.message
          }
        }
        
        addToast('error', errorMessage)
      }
    } finally {
      setIsProcessing(false)
    }
  }

  const handleCancelModal = () => {
    setShowConfirmationModal(false)
  }

  const inputClass = "w-full px-2 py-1.5 bg-white dark:bg-gray-800 border border-gray-300 dark:border-gray-600 rounded-md text-gray-900 dark:text-gray-100 placeholder-gray-400 dark:placeholder-gray-500 focus:border-primary focus:ring-1 focus:ring-primary/20 outline-none transition-all duration-200 text-xs"
  const labelClass = "block text-[10px] font-semibold text-gray-700 dark:text-gray-300 mb-1"
  const sectionClass = "bg-gradient-to-br from-gray-50 to-gray-100/50 dark:from-gray-800/50 dark:to-gray-900/30 p-3 rounded-lg border border-gray-200/80 dark:border-gray-700/50 shadow-sm"

  return (
    <div className="flex flex-col h-screen overflow-hidden bg-gradient-to-br from-blue-50 via-indigo-50 to-purple-50 dark:from-gray-900 dark:via-gray-800 dark:to-gray-900">
      {/* Header */}
      <header className="sticky top-0 z-20 border-b border-gray-200/80 dark:border-gray-700/50 bg-white/80 dark:bg-gray-900/80 backdrop-blur-lg shadow-sm">
        <div className="mx-auto max-w-7xl px-4">
          <div className="flex h-12 items-center justify-between">
            <div className="flex items-center gap-2">
              <svg className="h-5 w-5 text-primary drop-shadow-sm" fill="none" viewBox="0 0 48 48">
                <path d="M13.8261 30.5736C16.7203 29.8826 20.2244 29.4783 24 29.4783C27.7756 29.4783 31.2797 29.8826 34.1739 30.5736C36.9144 31.2278 39.9967 32.7669 41.3563 33.8352L24.8486 7.36089C24.4571 6.73303 23.5429 6.73303 23.1514 7.36089L6.64374 33.8352C8.00331 32.7669 11.0856 31.2278 13.8261 30.5736Z" fill="currentColor"/>
              </svg>
              <div>
                <h1 className="text-sm font-bold text-gray-900 dark:text-white">AutoAdapt</h1>
                <p className="text-[9px] text-gray-500 dark:text-gray-400">Domain Adaptation Platform</p>
              </div>
            </div>
            <ConnectionStatus />
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-6xl px-4 py-3 min-h-full flex flex-col">
          {/* Breadcrumb */}
          <div className="flex items-center text-xs mb-2 sticky top-0 bg-gradient-to-br from-blue-50 via-indigo-50 to-purple-50 dark:from-gray-900 dark:via-gray-800 dark:to-gray-900 py-1.5">
            <button onClick={onNavigateHome} className="font-medium text-primary hover:text-primary/80 transition-colors">Home</button>
            <span className="mx-1.5 text-gray-400">/</span>
            <span className="font-medium text-gray-900 dark:text-white">New Instance</span>
          </div>

          {/* Page Title */}
          <div className="text-center mb-3">
            <h2 className="text-lg font-bold text-gray-900 dark:text-white mb-0.5">Configure Your Pipeline</h2>
            <p className="text-xs text-gray-600 dark:text-gray-400">
              Set up your domain adaptation task by providing project details, data configuration, and optimization parameters
            </p>
          </div>

          {/* Form */}
          <form onSubmit={handleSubmit} className="space-y-2.5 flex-1 flex flex-col">
            {/* Project Information Section */}
            <div className={sectionClass}>
              <div className="flex items-center gap-1.5 mb-2">
                <div className="flex items-center justify-center w-5 h-5 rounded-md bg-primary/10 text-primary text-sm">
                  🎯
                </div>
                <div>
                  <h3 className="text-sm font-bold text-gray-900 dark:text-white">Project Information</h3>
                  <p className="text-[10px] text-gray-600 dark:text-gray-400">Basic details about your project</p>
                </div>
              </div>
              
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                {/* Row 1: Project Name & Task Description */}
                <div>
                  <label htmlFor="projectName" className={labelClass}>
                    Project Name <span className="text-red-500">*</span>
                  </label>
                  <input 
                    type="text" 
                    id="projectName" 
                    name="projectName" 
                    value={formData.projectName} 
                    onChange={handleInputChange} 
                    required 
                    placeholder="e.g., math-qa-project" 
                    className={inputClass}
                    title="Enter a unique name for your project"
                  />
                </div>

                <div>
                  <label htmlFor="userTask" className={labelClass}>
                    Task Description <span className="text-red-500">*</span>
                  </label>
                  <input 
                    type="text" 
                    id="userTask" 
                    name="userTask" 
                    value={formData.userTask} 
                    onChange={handleInputChange} 
                    required 
                    placeholder="e.g., Question answering for medical domain" 
                    className={inputClass}
                    title="Describe what your model should accomplish"
                  />
                </div>

                {/* Row 2: User Task Description (Full Width, Expandable) */}
                <div className="lg:col-span-2">
                  <label htmlFor="additionalUserTask" className={labelClass}>
                    User Task Description <span className="text-red-500">*</span>
                  </label>
                  <textarea 
                    ref={userTaskTextareaRef}
                    id="additionalUserTask" 
                    name="additionalUserTask" 
                    value={formData.additionalUserTask} 
                    onChange={handleInputChange} 
                    required 
                    rows={1}
                    placeholder="e.g., We require a model which has been trained to answer math questions with high accuracy" 
                    className={`${inputClass} resize-none overflow-hidden transition-all`}
                    title="Detailed description of your task requirements"
                  />
                </div>

                <div className="lg:col-span-2">
                  <label htmlFor="userPreference" className={labelClass}>
                    User Preferences <span className="text-gray-400 text-[10px] font-normal">(Optional)</span>
                  </label>
                  <div className="space-y-1.5">
                    <div className="bg-blue-50 dark:bg-blue-900/20 border border-blue-200 dark:border-blue-800 rounded-md p-2">
                      <p className="text-[10px] text-blue-800 dark:text-blue-300 font-medium mb-1">📋 Guidelines:</p>
                      <ul className="text-[10px] text-blue-700 dark:text-blue-400 space-y-0.5 ml-1.5">
                        <li>• Use bullet points (<code className="bg-blue-100 dark:bg-blue-800/50 px-0.5 rounded text-[9px]">-</code>) for individual preferences</li>
                        <li>• Group related preferences under section headings (<code className="bg-blue-100 dark:bg-blue-800/50 px-0.5 rounded text-[9px]">##</code>)</li>
                        <li>• Use plain English, no strict key-value pairs needed</li>
                        <li>• Add explanations with HTML comments (<code className="bg-blue-100 dark:bg-blue-800/50 px-0.5 rounded text-[9px]">&lt;!-- comment --&gt;</code>) which are ignored</li>
                      </ul>
                    </div>
                    <textarea 
                      ref={userPreferenceTextareaRef}
                      id="userPreference" 
                      name="userPreference" 
                      value={formData.userPreference} 
                      onChange={handleInputChange} 
                      rows={4}
                      placeholder={`## Training\n- The model should be trained for at least 6 epochs\n- Avoid quantization to ensure maximum accuracy\n- Use the Qwen2.5-Math-7B-Instruct model`}
                      className={`${inputClass} resize-none overflow-hidden transition-all`}
                      title="Add specific requirements or preferences in Markdown format"
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* Domain Adaptation Technique Section */}
            <div className={sectionClass}>
              <div className="flex items-center gap-1.5 mb-2">
                <div className="flex items-center justify-center w-5 h-5 rounded-md bg-amber-500/10 text-amber-600 dark:text-amber-400 text-sm">
                  🔧
                </div>
                <div>
                  <h3 className="text-sm font-bold text-gray-900 dark:text-white">Domain Adaptation Technique</h3>
                  <p className="text-[10px] text-gray-600 dark:text-gray-400">Choose the adaptation strategy for your task</p>
                </div>
              </div>
              
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
                {([
                  { key: 'sft' as const, name: 'SFT', full: 'Supervised Fine-Tuning', desc: 'Fine-tune a model on your labeled dataset for domain-specific adaptation', icon: '🎯' },
                  { key: 'dpo' as const, name: 'DPO', full: 'Direct Preference Optimization', desc: 'Align model outputs with human preferences using preference data', icon: '⚖️' },
                  { key: 'rag' as const, name: 'RAG', full: 'Retrieval-Augmented Generation', desc: 'Enhance generation by retrieving relevant context from external knowledge sources', icon: '🔍' },
                ]).map((technique) => {
                  const isSelected = adaptationTechnique === technique.key
                  return (
                    <button
                      key={technique.key}
                      type="button"
                      onClick={() => setAdaptationTechnique(technique.key)}
                      className={`p-3 rounded-lg border-2 text-left transition-all duration-200 ${
                        isSelected
                          ? 'border-primary bg-primary/10 dark:bg-primary/20 shadow-md'
                          : 'border-gray-200 dark:border-gray-700 hover:border-primary/50 hover:bg-gray-50 dark:hover:bg-gray-800/50'
                      }`}
                    >
                      <div className="flex items-center gap-2 mb-1">
                        <span className="text-lg">{technique.icon}</span>
                        <span className={`text-sm font-bold ${isSelected ? 'text-primary' : 'text-gray-900 dark:text-white'}`}>{technique.name}</span>
                      </div>
                      <p className="text-[10px] font-medium text-gray-700 dark:text-gray-300 mb-0.5">{technique.full}</p>
                      <p className="text-[10px] text-gray-500 dark:text-gray-400">{technique.desc}</p>
                    </button>
                  )
                })}
              </div>
            </div>

            {adaptationTechnique && (<>

            {/* Data Configuration Section */}
            {(adaptationTechnique === 'sft' || adaptationTechnique === 'dpo') && (
            <div className={sectionClass}>
              <div className="flex items-center gap-1.5 mb-2">
                <div className="flex items-center justify-center w-5 h-5 rounded-md bg-blue-500/10 text-blue-600 dark:text-blue-400 text-sm">
                  📊
                </div>
                <div>
                  <h3 className="text-sm font-bold text-gray-900 dark:text-white">Data Configuration</h3>
                  <p className="text-[10px] text-gray-600 dark:text-gray-400">Upload datasets and configure data splits</p>
                </div>
              </div>
              
              {/* Row 1: Upload Buttons */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 mb-3">
                <div>
                  <label className={labelClass}>
                    Train Dataset <span className="text-red-500">*</span>
                  </label>
                  <div className="relative">
                    <input 
                      type="file" 
                      id="trainDataset" 
                      name="trainDataset" 
                      onChange={(e) => handleFileUpload(e, 'train')}
                      accept=".csv,.json,.xlsx"
                      className="hidden"
                    />
                    <label htmlFor="trainDataset" className="flex items-center justify-center w-full px-3 py-2 border-2 border-dashed border-blue-300 dark:border-blue-700 rounded-md cursor-pointer hover:bg-blue-50 dark:hover:bg-blue-900/10 transition-all duration-200 bg-blue-50/30 dark:bg-blue-900/5">
                      <div className="text-center">
                        <svg className="mx-auto h-4 w-4 text-blue-500 mb-0.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                        </svg>
                        <p className="text-xs font-semibold text-blue-600 dark:text-blue-400">Upload Train Dataset</p>
                        <p className="text-[10px] text-gray-500 dark:text-gray-400">CSV, JSON, or XLSX</p>
                      </div>
                    </label>
                  </div>
                  {formData.trainDatasetName && (
                    <div className="mt-1.5 p-1.5 bg-green-50 dark:bg-green-900/20 border border-green-200 dark:border-green-800 rounded text-xs text-green-800 dark:text-green-400 flex items-center justify-between">
                      <span className="flex items-center gap-1.5">
                        <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                        </svg>
                        {formData.trainDatasetName}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleClearFile('train')}
                        className="text-green-600 dark:text-green-400 hover:text-red-600 dark:hover:text-red-400 transition-colors"
                        title="Remove file"
                      >
                        <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                        </svg>
                      </button>
                    </div>
                  )}
                </div>

                <div>
                  <label className={labelClass}>
                    Test Dataset <span className="text-gray-400 text-[10px] font-normal">(Optional)</span>
                  </label>
                  <div className="relative">
                    <input 
                      type="file" 
                      id="testDataset" 
                      name="testDataset" 
                      onChange={(e) => handleFileUpload(e, 'test')}
                      accept=".csv,.json,.xlsx"
                      className="hidden"
                    />
                    <label htmlFor="testDataset" className="flex items-center justify-center w-full px-3 py-2 border-2 border-dashed border-purple-300 dark:border-purple-700 rounded-md cursor-pointer hover:bg-purple-50 dark:hover:bg-purple-900/10 transition-all duration-200 bg-purple-50/30 dark:bg-purple-900/5">
                      <div className="text-center">
                        <svg className="mx-auto h-4 w-4 text-purple-500 mb-0.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                        </svg>
                        <p className="text-xs font-semibold text-purple-600 dark:text-purple-400">Upload Test Dataset</p>
                        <p className="text-[10px] text-gray-500 dark:text-gray-400">CSV, JSON, or XLSX</p>
                      </div>
                    </label>
                  </div>
                  {formData.testDatasetName && (
                    <div className="mt-1.5 p-1.5 bg-green-50 dark:bg-green-900/20 border border-green-200 dark:border-green-800 rounded text-xs text-green-800 dark:text-green-400 flex items-center justify-between">
                      <span className="flex items-center gap-1.5">
                        <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                        </svg>
                        {formData.testDatasetName}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleClearFile('test')}
                        className="text-green-600 dark:text-green-400 hover:text-red-600 dark:hover:text-red-400 transition-colors"
                        title="Remove file"
                      >
                        <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                        </svg>
                      </button>
                    </div>
                  )}
                </div>
              </div>

              {/* Row 2: Column Names */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 mb-3">
                <div>
                  <label htmlFor="inputColumn" className={labelClass}>
                    Input Column Name <span className="text-red-500">*</span>
                  </label>
                  <input 
                    type="text" 
                    id="inputColumn" 
                    name="inputColumn" 
                    value={formData.inputColumn} 
                    onChange={handleInputChange} 
                    required 
                    placeholder="e.g., question" 
                    className={inputClass}
                    title="Name of the input column in your dataset"
                  />
                </div>

                <div>
                  <label htmlFor="responseColumn" className={labelClass}>
                    Response Column Name <span className="text-red-500">*</span>
                  </label>
                  <input 
                    type="text" 
                    id="responseColumn" 
                    name="responseColumn" 
                    value={formData.responseColumn} 
                    onChange={handleInputChange} 
                    required 
                    placeholder="e.g., answer" 
                    className={inputClass}
                    title="Name of the response/target column in your dataset"
                  />
                </div>
              </div>

              {/* Rejected Column (DPO only) */}
              {adaptationTechnique === 'dpo' && (
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 mb-3">
                  <div>
                    <label htmlFor="rejectedColumn" className={labelClass}>
                      Rejected Column Name <span className="text-red-500">*</span>
                    </label>
                    <input 
                      type="text" 
                      id="rejectedColumn" 
                      name="rejectedColumn" 
                      value={formData.rejectedColumn} 
                      onChange={handleInputChange} 
                      required 
                      placeholder="e.g., rejected" 
                      className={inputClass}
                      title="Name of the rejected response column in your dataset (for DPO)"
                    />
                  </div>
                </div>
              )}

              {/* Dataset Format */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 mb-3">
                <div>
                  <label htmlFor="datasetFormat" className={labelClass}>
                    Dataset Format <span className="text-red-500">*</span>
                  </label>
                  <div className="relative">
                    <select 
                      id="datasetFormat" 
                      name="datasetFormat" 
                      value={formData.datasetFormat} 
                      onChange={handleInputChange}
                      className={`${inputClass} appearance-none cursor-pointer pr-8`}
                      title="Format of the training dataset"
                    >
                      <option value="csv">CSV</option>
                      <option value="json">JSON</option>
                      <option value="jsonl">JSONL</option>
                      <option value="parquet">Parquet</option>
                      <option value="hf_dataset">HuggingFace Dataset</option>
                    </select>
                    <div className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-gray-600 dark:text-gray-400">
                      <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth={2}>
                        <path strokeLinecap="round" strokeLinejoin="round" d="M19 14l-7 7m0 0l-7-7m7 7V3" />
                      </svg>
                    </div>
                  </div>
                </div>
              </div>

              {/* Row 3: Ratios */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                <div>
                  <label htmlFor="testRatio" className={labelClass}>
                    Test Ratio <span className="text-red-500">*</span>
                  </label>
                  <input 
                    type="number" 
                    id="testRatio" 
                    name="testRatio" 
                    value={formData.testRatio} 
                    onChange={handleInputChange} 
                    step="0.01" 
                    min="0" 
                    max="1" 
                    className={inputClass}
                    title="Proportion of data for testing (0-1)"
                  />
                </div>

                <div>
                  <label htmlFor="validationRatio" className={labelClass}>
                    Validation Ratio <span className="text-red-500">*</span>
                  </label>
                  <input 
                    type="number" 
                    id="validationRatio" 
                    name="validationRatio" 
                    value={formData.validationRatio} 
                    onChange={handleInputChange} 
                    required 
                    step="0.01" 
                    min="0" 
                    max="1" 
                    className={inputClass}
                    title="Proportion of data for validation (0-1)"
                  />
                </div>
              </div>
            </div>
            )}

            {/* RAG Data Configuration Section */}
            {adaptationTechnique === 'rag' && (
            <div className={sectionClass}>
              <div className="flex items-center gap-1.5 mb-2">
                <div className="flex items-center justify-center w-5 h-5 rounded-md bg-teal-500/10 text-teal-600 dark:text-teal-400 text-sm">
                  🔍
                </div>
                <div>
                  <h3 className="text-sm font-bold text-gray-900 dark:text-white">RAG Data Configuration</h3>
                  <p className="text-[10px] text-gray-600 dark:text-gray-400">Configure Retrieval-Augmented Generation data sources</p>
                </div>
              </div>
              
              {/* Row 1: File Uploads */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 mb-3">
                <div>
                  <label className={labelClass}>
                    Documents File <span className="text-gray-400 text-[10px] font-normal">(Optional)</span>
                  </label>
                  <div className="relative">
                    <input 
                      type="file" 
                      id="ragDocumentsFile" 
                      name="ragDocumentsFile" 
                      onChange={(e) => handleFileUpload(e, 'ragDocuments')}
                      accept=".csv,.json,.xlsx"
                      className="hidden"
                    />
                    <label htmlFor="ragDocumentsFile" className="flex items-center justify-center w-full px-3 py-2 border-2 border-dashed border-teal-300 dark:border-teal-700 rounded-md cursor-pointer hover:bg-teal-50 dark:hover:bg-teal-900/10 transition-all duration-200 bg-teal-50/30 dark:bg-teal-900/5">
                      <div className="text-center">
                        <svg className="mx-auto h-4 w-4 text-teal-500 mb-0.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                        </svg>
                        <p className="text-xs font-semibold text-teal-600 dark:text-teal-400">Upload Documents CSV</p>
                        <p className="text-[10px] text-gray-500 dark:text-gray-400">CSV containing the raw knowledge</p>
                      </div>
                    </label>
                  </div>
                  {formData.ragDocumentsFileName && (
                    <div className="mt-1.5 p-1.5 bg-green-50 dark:bg-green-900/20 border border-green-200 dark:border-green-800 rounded text-xs text-green-800 dark:text-green-400 flex items-center justify-between">
                      <span className="flex items-center gap-1.5">
                        <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                        </svg>
                        {formData.ragDocumentsFileName}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleClearFile('ragDocuments')}
                        className="text-green-600 dark:text-green-400 hover:text-red-600 dark:hover:text-red-400 transition-colors"
                        title="Remove file"
                      >
                        <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                        </svg>
                      </button>
                    </div>
                  )}
                </div>

                <div>
                  <label className={labelClass}>
                    RAG Test Dataset <span className="text-gray-400 text-[10px] font-normal">(Optional)</span>
                  </label>
                  <div className="relative">
                    <input 
                      type="file" 
                      id="ragTestDatasetFile" 
                      name="ragTestDatasetFile" 
                      onChange={(e) => handleFileUpload(e, 'ragTestDataset')}
                      accept=".csv,.json,.xlsx"
                      className="hidden"
                    />
                    <label htmlFor="ragTestDatasetFile" className="flex items-center justify-center w-full px-3 py-2 border-2 border-dashed border-teal-300 dark:border-teal-700 rounded-md cursor-pointer hover:bg-teal-50 dark:hover:bg-teal-900/10 transition-all duration-200 bg-teal-50/30 dark:bg-teal-900/5">
                      <div className="text-center">
                        <svg className="mx-auto h-4 w-4 text-teal-500 mb-0.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                        </svg>
                        <p className="text-xs font-semibold text-teal-600 dark:text-purple-400">Upload RAG Test Dataset</p>
                        <p className="text-[10px] text-gray-500 dark:text-gray-400">CSV, JSON, or XLSX</p>
                      </div>
                    </label>
                  </div>
                  {formData.ragTestDatasetFileName && (
                    <div className="mt-1.5 p-1.5 bg-green-50 dark:bg-green-900/20 border border-green-200 dark:border-green-800 rounded text-xs text-green-800 dark:text-green-400 flex items-center justify-between">
                      <span className="flex items-center gap-1.5">
                        <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                        </svg>
                        {formData.ragTestDatasetFileName}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleClearFile('ragTestDataset')}
                        className="text-green-600 dark:text-green-400 hover:text-red-600 dark:hover:text-red-400 transition-colors"
                        title="Remove file"
                      >
                        <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                        </svg>
                      </button>
                    </div>
                  )}
                </div>
              </div>

              {/* Row 2: Column Names & Collection */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 mb-3">
                <div>
                  <label htmlFor="ragDocumentsColumn" className={labelClass}>
                    Documents Column Name
                  </label>
                  <input 
                    type="text" 
                    id="ragDocumentsColumn" 
                    name="ragDocumentsColumn" 
                    value={formData.ragDocumentsColumn} 
                    onChange={handleInputChange} 
                    placeholder="e.g., text" 
                    className={inputClass}
                    title="Column in the documents CSV containing the text to ingest"
                  />
                </div>

                <div>
                  <label htmlFor="ragTestInputColumn" className={labelClass}>
                    Test Input Column Name
                  </label>
                  <input 
                    type="text" 
                    id="ragTestInputColumn" 
                    name="ragTestInputColumn" 
                    value={formData.ragTestInputColumn} 
                    onChange={handleInputChange} 
                    placeholder="e.g., question" 
                    className={inputClass}
                    title="Column in the test dataset containing the prompts"
                  />
                </div>
              </div>

              {/* Row 3: Test Output Column & Test Dataset Format */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 mb-3">
                <div>
                  <label htmlFor="ragTestOutputColumn" className={labelClass}>
                    Test Output Column Name
                  </label>
                  <input 
                    type="text" 
                    id="ragTestOutputColumn" 
                    name="ragTestOutputColumn" 
                    value={formData.ragTestOutputColumn} 
                    onChange={handleInputChange} 
                    placeholder="e.g., answer" 
                    className={inputClass}
                    title="Column in the test dataset containing ground truth answers"
                  />
                </div>

                <div>
                  <label htmlFor="ragTestDatasetFormat" className={labelClass}>
                    Test Dataset Format
                  </label>
                  <div className="relative">
                    <select 
                      id="ragTestDatasetFormat" 
                      name="ragTestDatasetFormat" 
                      value={formData.ragTestDatasetFormat} 
                      onChange={handleInputChange}
                      className={`${inputClass} appearance-none cursor-pointer pr-8`}
                      title="Format of the RAG test dataset"
                    >
                      <option value="csv">CSV</option>
                      <option value="json">JSON</option>
                      <option value="jsonl">JSONL</option>
                      <option value="hf_dataset">HuggingFace Dataset</option>
                    </select>
                    <div className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-gray-600 dark:text-gray-400">
                      <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth={2}>
                        <path strokeLinecap="round" strokeLinejoin="round" d="M19 14l-7 7m0 0l-7-7m7 7V3" />
                      </svg>
                    </div>
                  </div>
                </div>
              </div>

              {/* Row 4: Collection Name & Chroma DB Path */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3">
                <div>
                  <label htmlFor="ragCollectionName" className={labelClass}>
                    Collection Name
                  </label>
                  <input 
                    type="text" 
                    id="ragCollectionName" 
                    name="ragCollectionName" 
                    value={formData.ragCollectionName} 
                    onChange={handleInputChange} 
                    placeholder="e.g., my_knowledge_base" 
                    className={inputClass}
                    title="Name for the ChromaDB collection"
                  />
                </div>

                <div>
                  <label htmlFor="ragChromaDbPath" className={labelClass}>
                    Chroma DB Path <span className="text-gray-400 text-[10px] font-normal">(defaults to project/data/chroma_db)</span>
                  </label>
                  <input 
                    type="text" 
                    id="ragChromaDbPath" 
                    name="ragChromaDbPath" 
                    value={formData.ragChromaDbPath} 
                    onChange={handleInputChange} 
                    placeholder="Leave blank for default path" 
                    className={inputClass}
                    title="Path where the ChromaDB database will be created"
                  />
                </div>
              </div>
            </div>
            )}

            {/* HPO Configuration Section */}
            {adaptationTechnique !== 'rag' && (
            <div className={sectionClass}>
              <div className="flex items-center gap-1.5 mb-2">
                <div className="flex items-center justify-center w-5 h-5 rounded-md bg-purple-500/10 text-purple-600 dark:text-purple-400 text-sm">
                  ⚙️
                </div>
                <div>
                  <h3 className="text-sm font-bold text-gray-900 dark:text-white">HPO Configuration</h3>
                  <p className="text-[10px] text-gray-600 dark:text-gray-400">Hyperparameter optimization settings</p>
                </div>
              </div>
              
              <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
                <div>
                  <label htmlFor="nTrials" className={labelClass}>
                    Number of Trials <span className="text-red-500">*</span>
                  </label>
                  <input 
                    type="number" 
                    id="nTrials" 
                    name="nTrials" 
                    value={formData.nTrials} 
                    onChange={handleInputChange} 
                    required 
                    min="1" 
                    className={inputClass}
                    title="Number of optimization trials to run"
                  />
                </div>

                <div>
                  <label htmlFor="coresetTrainRatio" className={labelClass}>
                    Coreset Training Ratio <span className="text-red-500">*</span>
                  </label>
                  <input 
                    type="number" 
                    id="coresetTrainRatio" 
                    name="coresetTrainRatio" 
                    value={formData.coresetTrainRatio} 
                    onChange={handleInputChange} 
                    required 
                    step="0.001" 
                    min="0" 
                    max="1" 
                    className={inputClass}
                    title="Ratio of data to use for coreset training (0-1)"
                  />
                </div>

                <div>
                  <label htmlFor="coresetValRatio" className={labelClass}>
                    Coreset Validation Ratio <span className="text-red-500">*</span>
                  </label>
                  <input 
                    type="number" 
                    id="coresetValRatio" 
                    name="coresetValRatio" 
                    value={formData.coresetValRatio} 
                    onChange={handleInputChange} 
                    required 
                    step="0.001" 
                    min="0" 
                    max="1" 
                    className={inputClass}
                    title="Ratio of data to use for coreset validation (0-1)"
                  />
                </div>
              </div>
            </div>
            )}

            {/* Plan Configuration Section */}
            <div className={sectionClass}>
              <div className="flex items-center gap-1.5 mb-2">
                <div className="flex items-center justify-center w-5 h-5 rounded-md bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 text-sm">
                  🧭
                </div>
                <div>
                  <h3 className="text-sm font-bold text-gray-900 dark:text-white">Plan Configuration</h3>
                  <p className="text-[10px] text-gray-600 dark:text-gray-400">Control collaborative planning behaviour</p>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
                <div>
                  <label htmlFor="roundDebate" className={labelClass}>
                    Round Debate Count <span className="text-red-500">*</span>
                  </label>
                  <input
                    type="text"
                    id="roundDebate"
                    name="roundDebate"
                    value={formData.roundDebate}
                    onChange={handleInputChange}
                    required
                    inputMode="numeric"
                    pattern="[1-5]"
                    maxLength={1}
                    placeholder="1"
                    className={inputClass}
                    title="Enter how many collaborative debate rounds to run (1-5)"
                  />
                  <p className="text-[10px] text-gray-500 dark:text-gray-400 mt-1">
                    Provide an integer between 1 and 5 to tune the planner's iterative refinement depth.
                  </p>
                </div>
              </div>
            </div>

{/* HPO Metric Section */}
            {adaptationTechnique !== 'rag' && (
            <div className={sectionClass}>
              <div className="flex items-center gap-1.5 mb-2">
                <div className="flex items-center justify-center w-5 h-5 rounded-md bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 text-sm">
                  📊
                </div>
                <div>
                  <h3 className="text-sm font-bold text-gray-900 dark:text-white">Evaluation Metric</h3>
                  <p className="text-[10px] text-gray-600 dark:text-gray-400">Select the metric to optimize during hyperparameter optimization</p>
                </div>
              </div>

              <div>
                <label htmlFor="hpoMetric" className={labelClass}>
                  HPO Metric <span className="text-red-500">*</span>
                </label>
                <div className="relative">
                  <select 
                    id="hpoMetric" 
                    name="hpoMetric" 
                    value={formData.hpoMetric} 
                    onChange={handleInputChange}
                    className={`${inputClass} appearance-none cursor-pointer pr-8`}
                    title="Select the metric to optimize during HPO"
                  >
                    <option value="bleu">BLEU</option>
                    <option value="llm_as_judge">LLM as Judge</option>
                  </select>
                  <div className="pointer-events-none absolute right-2 top-1/2 -translate-y-1/2 text-gray-600 dark:text-gray-400">
                    <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24" strokeWidth={2}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M19 14l-7 7m0 0l-7-7m7 7V3" />
                    </svg>
                  </div>
                </div>
                <p className="text-[10px] text-gray-500 dark:text-gray-400 mt-1">
                  {formData.hpoMetric === 'bleu' 
                    ? 'Automatic metric for comparing machine-translated text to reference translations'
                    : 'Large language model evaluates response quality based on custom criteria'
                  }
                </p>
              </div>

              {formData.hpoMetric === 'llm_as_judge' && (
                <div className="mt-3">
                  <label htmlFor="llmEvalSystemPrompt" className={labelClass}>
                    LLM Evaluation System Prompt <span className="text-red-500">*</span>
                  </label>
                  <textarea 
                    ref={llmEvalSystemPromptRef}
                    id="llmEvalSystemPrompt" 
                    name="llmEvalSystemPrompt" 
                    value={formData.llmEvalSystemPrompt} 
                    onChange={handleInputChange} 
                    placeholder="Enter the system prompt that will guide the LLM evaluator. This prompt defines how the model should evaluate responses." 
                    rows={1}
                    className={`${inputClass} resize-none`}
                    title="System prompt to guide the LLM evaluator"
                    style={{ overflow: 'hidden' }}
                  />
                  <p className="text-[10px] text-gray-500 dark:text-gray-400 mt-1">
                    Provide detailed evaluation criteria and guidelines for the LLM judge
                  </p>
                </div>
              )}
            </div>
            )}

            {/* ACG Graph Section */}
            <div className={sectionClass}>
              <div className="flex items-center gap-1.5 mb-2">
                <div className="flex items-center justify-center w-5 h-5 rounded-md bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 text-sm">
                  📊
                </div>
                <div>
                  <h3 className="text-sm font-bold text-gray-900 dark:text-white">ACG Graph</h3>
                  <p className="text-[10px] text-gray-600 dark:text-gray-400">Upload the adaptation configuration graph to optimize the pipeline</p>
                </div>
              </div>

               {/* Row 1: Upload Buttons */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 mb-3">

                <div>
                  <label className={labelClass}>
                    ACG Graph <span className="text-gray-400 text-[10px] font-normal">(Optional)</span>
                  </label>
                  <div className="relative">
                    <input 
                      type="file" 
                      id="acgGraph" 
                      name="acgGraph" 
                      onChange={(e) => handleFileUpload(e, 'ACG')}
                      accept=".json"
                      className="hidden"
                    />
                    <label htmlFor="acgGraph" className="flex items-center justify-center w-full px-3 py-2 border-2 border-dashed border-purple-300 dark:border-purple-700 rounded-md cursor-pointer hover:bg-purple-50 dark:hover:bg-purple-900/10 transition-all duration-200 bg-purple-50/30 dark:bg-purple-900/5">
                      <div className="text-center">
                        <svg className="mx-auto h-4 w-4 text-purple-500 mb-0.5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                        </svg>
                        <p className="text-xs font-semibold text-purple-600 dark:text-purple-400">Upload ACG Graph</p>
                        <p className="text-[10px] text-gray-500 dark:text-gray-400">JSON</p>
                      </div>
                    </label>
                  </div>
                  {formData.acgGraphName && (
                    <div className="mt-1.5 p-1.5 bg-green-50 dark:bg-green-900/20 border border-green-200 dark:border-green-800 rounded text-xs text-green-800 dark:text-green-400 flex items-center justify-between">
                      <span className="flex items-center gap-1.5">
                        <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                        </svg>
                        {formData.acgGraphName}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleClearFile('ACG')}
                        className="text-green-600 dark:text-green-400 hover:text-red-600 dark:hover:text-red-400 transition-colors"
                        title="Remove file"
                      >
                        <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                        </svg>
                      </button>
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Action Buttons */}
            <div className="flex items-center justify-between pt-4 mt-auto gap-2">
              <button 
                type="button" 
                onClick={onNavigateHome} 
                className="px-3 py-1.5 text-xs font-semibold text-gray-700 dark:text-gray-300 hover:bg-gray-100 dark:hover:bg-gray-800 rounded-md transition-all duration-200 border border-gray-300 dark:border-gray-600"
              >
                Cancel
              </button>
              
              <button 
                type="submit" 
                disabled={isValidating} 
                className={`px-4 py-1.5 font-bold text-xs rounded-md flex items-center gap-1.5 shadow-lg transition-all duration-200 ${
                  isValidating 
                    ? 'bg-gray-400 cursor-not-allowed' 
                    : 'bg-primary text-white hover:bg-primary/90 hover:shadow-xl transform hover:-translate-y-0.5'
                }`}
              >
                {isValidating ? (
                  <>
                    <div className="animate-spin h-3 w-3 border-2 border-white border-t-transparent rounded-full"></div>
                    <span>Validating...</span>
                  </>
                ) : (
                  <>
                    <svg className="w-3 h-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                    </svg>
                    <span>Save Configuration</span>
                  </>
                )}
              </button>
            </div>
            </>)}
          </form>

          {/* Confirmation Modal */}
          <ConfirmationModal 
            isOpen={showConfirmationModal}
            projectName={formData.projectName}
            onConfirm={handleConfirmAndGeneratePlan}
            onCancel={handleCancelModal}
            isLoading={isProcessing}
          />
        </div>
      </main>
    </div>
  )
}

export default NewInstancePage
