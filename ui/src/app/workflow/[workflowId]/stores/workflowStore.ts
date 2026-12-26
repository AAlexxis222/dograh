import { ReactFlowInstance } from '@xyflow/react';
import { EdgeChange,NodeChange } from '@xyflow/system';
import { create } from 'zustand';

import { WorkflowError } from '@/client/types.gen';
import { FlowEdge, FlowNode } from '@/components/flow/types';

import { canvasAfterSave } from '../utils/savedCanvas';

interface HistoryState {
  nodes: FlowNode[];
  edges: FlowEdge[];
  workflowName: string;
}

interface WorkflowState {
  // Workflow identification
  workflowId: number | null;
  /** The saved version on screen; null for the one being edited. */
  versionId: number | null;
  workflowName: string;

  // Flow state
  nodes: FlowNode[];
  edges: FlowEdge[];

  // History for undo/redo
  history: HistoryState[];
  historyIndex: number;

  // UI state (not tracked in history)
  isDirty: boolean;
  isAddNodePanelOpen: boolean;

  // Validation state
  workflowValidationErrors: WorkflowError[];

  // Configuration
  templateContextVariables: Record<string, string>;

  // ReactFlow instance reference
  rfInstance: ReactFlowInstance<FlowNode, FlowEdge> | null;
}

interface WorkflowActions {
  // Initialization
  initializeWorkflow: (
    workflowId: number,
    workflowName: string,
    nodes: FlowNode[],
    edges: FlowEdge[],
    templateContextVariables?: Record<string, string>,
    versionId?: number | null
  ) => void;

  // History management
  commitDeletion: () => void;
  undo: () => void;
  redo: () => void;
  canUndo: () => boolean;
  canRedo: () => boolean;

  // Node operations
  setNodes: (nodes: FlowNode[], changes?: NodeChange<FlowNode>[]) => void;
  addNode: (node: FlowNode) => void;
  updateNode: (nodeId: string, updates: Partial<FlowNode>) => void;
  deleteNode: (nodeId: string) => void;

  /** The answer to a save of `sent`: the server's canvas, except what was edited since. */
  applySavedCanvas: (
    sent: { nodes: FlowNode[]; edges: FlowEdge[] },
    saved?: { nodes?: FlowNode[]; edges?: FlowEdge[] }
  ) => void;

  // Edge operations
  setEdges: (edges: FlowEdge[], changes?: EdgeChange<FlowEdge>[]) => void;
  addEdge: (edge: FlowEdge) => void;
  updateEdge: (edgeId: string, updates: Partial<FlowEdge>) => void;
  deleteEdge: (edgeId: string) => void;

  // Workflow metadata
  setWorkflowName: (name: string) => void;
  /** The name the server now has; nothing to save, and nothing to do if another workflow is open. */
  applySavedName: (workflowId: number, name: string) => void;
  // How the agent was first created (builder|template|blank|unknown), for
  // analytics attribution on manual node edits/deletes. Not history-tracked.
  createdVia: string | null;
  setCreatedVia: (value: string | null) => void;
  setTemplateContextVariables: (variables: Record<string, string>) => void;

  // UI state
  setIsDirty: (isDirty: boolean) => void;
  setIsAddNodePanelOpen: (isOpen: boolean) => void;

  // Validation
  setWorkflowValidationErrors: (errors: WorkflowError[]) => void;
  markNodeAsInvalid: (nodeId: string, message: string) => void;
  markEdgeAsInvalid: (edgeId: string, message: string) => void;
  clearValidationErrors: () => void;

  // ReactFlow instance
  setRfInstance: (instance: ReactFlowInstance<FlowNode, FlowEdge> | null) => void;

  // Clear store (for cleanup)
  clearStore: () => void;
}

type WorkflowStore = WorkflowState & WorkflowActions;

const MAX_HISTORY_SIZE = 50;

const commitHistory = (
  state: Pick<WorkflowState, 'history' | 'historyIndex'>,
  snapshot: HistoryState
): Pick<
  WorkflowState,
  'nodes' | 'edges' | 'workflowName' | 'history' | 'historyIndex' | 'isDirty'
> => {
  const history = [
    ...state.history.slice(0, state.historyIndex + 1),
    snapshot,
  ];

  if (history.length > MAX_HISTORY_SIZE) {
    history.shift();
  }

  return {
    ...snapshot,
    history,
    historyIndex: history.length - 1,
    isDirty: true,
  };
};

// Create the store
export const useWorkflowStore = create<WorkflowStore>((set, get) => ({
  // Initial state
  workflowId: null,
  versionId: null,
  workflowName: '',
  createdVia: null,
  nodes: [],
  edges: [],
  history: [],
  historyIndex: -1,
  isDirty: false,
  isAddNodePanelOpen: false,
  workflowValidationErrors: [],
  templateContextVariables: {},
  rfInstance: null,

  // Actions
  initializeWorkflow: (workflowId, workflowName, nodes, edges, templateContextVariables = {}, versionId = null) => {
    const initialHistory: HistoryState = { nodes, edges, workflowName };
    set({
      workflowId,
      versionId,
      workflowName,
      nodes,
      edges,
      templateContextVariables,
      isDirty: false,
      workflowValidationErrors: [],
      history: [initialHistory],
      historyIndex: 0,
    });
  },

  commitDeletion: () => {
    set((state) =>
      commitHistory(state, {
        nodes: state.nodes,
        edges: state.edges,
        workflowName: state.workflowName,
      })
    );
  },

  undo: () => {
    const state = get();
    if (state.historyIndex > 0) {
      const newIndex = state.historyIndex - 1;
      const historicState = state.history[newIndex];
      set({
        nodes: historicState.nodes,
        edges: historicState.edges,
        workflowName: historicState.workflowName,
        historyIndex: newIndex,
        isDirty: true,
      });
    }
  },

  redo: () => {
    const state = get();
    if (state.historyIndex < state.history.length - 1) {
      const newIndex = state.historyIndex + 1;
      const historicState = state.history[newIndex];
      set({
        nodes: historicState.nodes,
        edges: historicState.edges,
        workflowName: historicState.workflowName,
        historyIndex: newIndex,
        isDirty: true,
      });
    }
  },

  canUndo: () => {
    const state = get();
    return state.historyIndex > 0;
  },

  canRedo: () => {
    const state = get();
    return state.historyIndex < state.history.length - 1;
  },

  setNodes: (nodes, changes) => {
    // Determine whether to push to history and set isDirty based on change types
    if (changes && changes.length > 0) {
      const hasAddChanges = changes.some(change => change.type === 'add');
      // React Flow emits edge and node removals separately. They are committed
      // together from onDelete after both live-state updates have completed.
      const hasRemoveChanges = changes.some(change => change.type === 'remove');

      // Check for position changes - only push to history when drag ENDS (dragging: false)
      // but still mark as dirty during dragging
      const hasDragEndChanges = changes.some(change =>
        change.type === 'position' && change.dragging === false
      );
      const isActiveDragging = changes.some(change =>
        change.type === 'position' && change.dragging === true
      );

      if (hasAddChanges || hasDragEndChanges) {
        set((state) =>
          commitHistory(state, {
            nodes,
            edges: state.edges,
            workflowName: state.workflowName,
          })
        );
      } else if (hasRemoveChanges || isActiveDragging) {
        // During active dragging or deletion, update nodes before committing.
        set({ nodes, isDirty: true });
      } else {
        // For selection changes or dimension updates, don't push to history or set dirty
        set({ nodes });
      }
    } else {
      // No changes provided, just update nodes without history
      set({ nodes });
    }
  },

  addNode: (node) => {
    set((state) => {
      const nodes = [...state.nodes, node];
      return commitHistory(state, {
        nodes,
        edges: state.edges,
        workflowName: state.workflowName,
      });
    });
  },

  updateNode: (nodeId, updates) => {
    set((state) => {
      const nodes = state.nodes.map((node) =>
        node.id === nodeId ? { ...node, ...updates } : node
      );
      return commitHistory(state, {
        nodes,
        edges: state.edges,
        workflowName: state.workflowName,
      });
    });
  },

  deleteNode: (nodeId) => {
    set((state) => {
      const nodes = state.nodes.filter((node) => node.id !== nodeId);
      const edges = state.edges.filter(
        (edge) => edge.source !== nodeId && edge.target !== nodeId
      );
      return commitHistory(state, {
        nodes,
        edges,
        workflowName: state.workflowName,
      });
    });
  },

  applySavedCanvas: (sent, saved) => set((state) => canvasAfterSave(state, sent, saved)),

  setEdges: (edges, changes) => {
    // Determine whether to push to history and set isDirty based on change types
    if (changes && changes.length > 0) {
      const hasImmediateHistoryChanges = changes.some(change =>
        change.type === 'add' ||
        change.type === 'replace'
      );
      const hasRemoveChanges = changes.some(change => change.type === 'remove');

      if (hasImmediateHistoryChanges) {
        set((state) =>
          commitHistory(state, {
            nodes: state.nodes,
            edges,
            workflowName: state.workflowName,
          })
        );
      } else if (hasRemoveChanges) {
        // React Flow calls onDelete after all edge and node removals.
        set({ edges, isDirty: true });
      } else {
        // For selection changes, don't push to history
        set({ edges });
      }
    } else {
      // No changes provided, just update edges without history
      set({ edges });
    }
  },

  addEdge: (edge) => {
    set((state) => {
      const edges = [...state.edges, edge];
      return commitHistory(state, {
        nodes: state.nodes,
        edges,
        workflowName: state.workflowName,
      });
    });
  },

  updateEdge: (edgeId, updates) => {
    set((state) => {
      const edges = state.edges.map((edge) =>
        edge.id === edgeId ? { ...edge, ...updates } : edge
      );
      return commitHistory(state, {
        nodes: state.nodes,
        edges,
        workflowName: state.workflowName,
      });
    });
  },

  deleteEdge: (edgeId) => {
    set((state) => {
      const edges = state.edges.filter((edge) => edge.id !== edgeId);
      return commitHistory(state, {
        nodes: state.nodes,
        edges,
        workflowName: state.workflowName,
      });
    });
  },

  setWorkflowName: (workflowName) => {
    set((state) =>
      commitHistory(state, {
        nodes: state.nodes,
        edges: state.edges,
        workflowName,
      })
    );
  },

  applySavedName: (workflowId, workflowName) => {
    if (get().workflowId !== workflowId) return;
    // Undo restores the name of a history entry; the old one would revert the rename.
    set((state) => ({ workflowName, history: state.history.map((entry) => ({ ...entry, workflowName })) }));
  },

  setCreatedVia: (createdVia) => set({ createdVia }),

  setTemplateContextVariables: (templateContextVariables) => {
    set({ templateContextVariables });
  },

  setIsDirty: (isDirty) => {
    set({ isDirty });
  },

  setIsAddNodePanelOpen: (isAddNodePanelOpen) => {
    set({ isAddNodePanelOpen });
  },

  setWorkflowValidationErrors: (workflowValidationErrors) => {
    set({ workflowValidationErrors });
  },

  markNodeAsInvalid: (nodeId, message) => {
    set((state) => ({
      nodes: state.nodes.map((node) =>
        node.id === nodeId
          ? { ...node, data: { ...node.data, invalid: true, validationMessage: message } }
          : node
      ),
    }));
  },

  markEdgeAsInvalid: (edgeId, message) => {
    set((state) => ({
      edges: state.edges.map((edge) =>
        edge.id === edgeId
          ? { ...edge, data: { ...edge.data, invalid: true, validationMessage: message } }
          : edge
      ),
    }));
  },

  clearValidationErrors: () => {
    set((state) => ({
      nodes: state.nodes.map((node) => ({
        ...node,
        data: { ...node.data, invalid: false, validationMessage: null },
      })),
      edges: state.edges.map((edge) => ({
        ...edge,
        data: { ...edge.data, invalid: false, validationMessage: null },
      })),
      workflowValidationErrors: [],
    }));
  },

  setRfInstance: (rfInstance) => {
    set({ rfInstance });
  },

  clearStore: () => {
    set({
      workflowId: null,
      versionId: null,
      workflowName: '',
      nodes: [],
      edges: [],
      history: [],
      historyIndex: -1,
      isDirty: false,
      isAddNodePanelOpen: false,
      workflowValidationErrors: [],
      templateContextVariables: {},
      rfInstance: null,
    });
  },
}));

/**
 * Whether the store still holds this version of this workflow (null: the one being
 * edited). An answer that arrives after its editor was left must not write: by then
 * the store belongs to another workflow, or to another version of the same one.
 */
export const isWorkflowOpen = (workflowId: number, versionId: number | null) => {
  const open = useWorkflowStore.getState();
  return open.workflowId === workflowId && open.versionId === versionId;
};

// Selectors for common use cases
export const useWorkflowNodes = () => useWorkflowStore((state) => state.nodes);
export const useWorkflowEdges = () => useWorkflowStore((state) => state.edges);
export const useWorkflowName = () => useWorkflowStore((state) => state.workflowName);
export const useWorkflowId = () => useWorkflowStore((state) => state.workflowId);
export const useWorkflowDirtyState = () => useWorkflowStore((state) => state.isDirty);
export const useWorkflowValidationErrors = () => useWorkflowStore((state) => state.workflowValidationErrors);

// Selector for undo/redo state
export const useUndoRedo = () => {
  const undo = useWorkflowStore((state) => state.undo);
  const redo = useWorkflowStore((state) => state.redo);
  const canUndo = useWorkflowStore((state) => state.canUndo());
  const canRedo = useWorkflowStore((state) => state.canRedo());

  return { undo, redo, canUndo, canRedo };
};
