import { useEffect, useRef, useCallback, useState } from "react";
import type { NetworkNode, NetworkEdge, Shape } from "../types";

export interface CollaborationMessage {
  type: "state-update" | "user-join" | "user-leave" | "cursor-move";
  sessionId: string;
  timestamp: number;
  payload?: {
    nodes?: NetworkNode[];
    edges?: NetworkEdge[];
    inputShape?: Shape;
    selectedNodeId?: string | null;
  };
}

export interface RemoteUser {
  sessionId: string;
  selectedNodeId: string | null;
  lastSeen: number;
}

export function useCollaboration(
  nodes: NetworkNode[],
  edges: NetworkEdge[],
  inputShape: Shape,
  _selectedNodeId: string | null,
  onRemoteUpdate: (nodes: NetworkNode[], edges: NetworkEdge[], inputShape: Shape) => void
) {
  const [sessionId] = useState(() => `user-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`);
  const channelRef = useRef<BroadcastChannel | null>(null);
  const [remoteUsers, setRemoteUsers] = useState<RemoteUser[]>([]);
  const [isConnected] = useState(() => typeof BroadcastChannel !== "undefined");
  const onRemoteUpdateRef = useRef(onRemoteUpdate);

  useEffect(() => {
    onRemoteUpdateRef.current = onRemoteUpdate;
  }, [onRemoteUpdate]);

  useEffect(() => {
    let channel: BroadcastChannel | null = null;
    try {
      channel = new BroadcastChannel("nn-architect-collab");
      channelRef.current = channel;

      channel.postMessage({
        type: "user-join",
        sessionId,
        timestamp: Date.now(),
      } satisfies CollaborationMessage);

      channel.onmessage = (event: MessageEvent<CollaborationMessage>) => {
        const msg = event.data;
        if (msg.sessionId === sessionId) return;

        switch (msg.type) {
          case "state-update":
            if (msg.payload) {
              onRemoteUpdateRef.current(
                msg.payload.nodes ?? [],
                msg.payload.edges ?? [],
                msg.payload.inputShape ?? [1, 3, 224, 224]
              );
            }
            break;
          case "user-join":
            setRemoteUsers((prev) => {
              if (prev.some((u) => u.sessionId === msg.sessionId)) return prev;
              return [...prev, { sessionId: msg.sessionId, selectedNodeId: null, lastSeen: msg.timestamp }];
            });
            break;
          case "user-leave":
            setRemoteUsers((prev) => prev.filter((u) => u.sessionId !== msg.sessionId));
            break;
          case "cursor-move":
            setRemoteUsers((prev) =>
              prev.map((u) =>
                u.sessionId === msg.sessionId
                  ? { ...u, selectedNodeId: msg.payload?.selectedNodeId ?? null, lastSeen: msg.timestamp }
                  : u
              )
            );
            break;
        }
      };

      return () => {
        const sid = sessionId;
        channel?.postMessage({
          type: "user-leave",
          sessionId: sid,
          timestamp: Date.now(),
        } satisfies CollaborationMessage);
        channel?.close();
        channelRef.current = null;
      };
    } catch {
      return undefined;
    }
  }, [sessionId]);

  const broadcastState = useCallback(() => {
    if (!channelRef.current) return;
    channelRef.current.postMessage({
      type: "state-update",
      sessionId,
      timestamp: Date.now(),
      payload: { nodes, edges, inputShape },
    } satisfies CollaborationMessage);
  }, [sessionId, nodes, edges, inputShape]);

  const broadcastCursor = useCallback((nodeId: string | null) => {
    if (!channelRef.current) return;
    channelRef.current.postMessage({
      type: "cursor-move",
      sessionId,
      timestamp: Date.now(),
      payload: { selectedNodeId: nodeId },
    } satisfies CollaborationMessage);
  }, [sessionId]);

  const lastBroadcastRef = useRef("");
  useEffect(() => {
    const stateKey = JSON.stringify({ n: nodes.length, e: edges.length, s: inputShape });
    if (stateKey !== lastBroadcastRef.current) {
      lastBroadcastRef.current = stateKey;
      broadcastState();
    }
  }, [nodes, edges, inputShape, broadcastState]);

  return { sessionId, remoteUsers, isConnected, broadcastCursor };
}
