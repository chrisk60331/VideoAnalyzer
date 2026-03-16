"""Tool definitions for the VideoAnalyzer assistant."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_transcript",
            "description": (
                "Get the full VTT transcript for the video, or a portion filtered "
                "by time range. Returns timestamped text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {
                        "type": "string",
                        "description": "The video ID",
                    },
                    "start_time": {
                        "type": "string",
                        "description": "Optional start timestamp (MM:SS or HH:MM:SS) to filter from",
                    },
                    "end_time": {
                        "type": "string",
                        "description": "Optional end timestamp (MM:SS or HH:MM:SS) to filter to",
                    },
                },
                "required": ["video_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_objects_at_time",
            "description": "Get all objects detected at a specific timestamp in the video.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {
                        "type": "string",
                        "description": "The video ID",
                    },
                    "timestamp": {
                        "type": "string",
                        "description": "Timestamp to query (MM:SS or HH:MM:SS)",
                    },
                },
                "required": ["video_id", "timestamp"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_scene_info",
            "description": (
                "Get detailed information about a specific scene including colors, "
                "objects, motion level, audio type, and any on-screen text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {
                        "type": "string",
                        "description": "The video ID",
                    },
                    "scene_index": {
                        "type": "integer",
                        "description": "The scene index (0-based)",
                    },
                },
                "required": ["video_id", "scene_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_object_timeline",
            "description": "Get the full timeline of when a specific object appears in the video.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {
                        "type": "string",
                        "description": "The video ID",
                    },
                    "object_label": {
                        "type": "string",
                        "description": "The object class name to look up (e.g. 'person', 'car', 'laptop')",
                    },
                },
                "required": ["video_id", "object_label"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_audio_segments",
            "description": "Get the audio segmentation timeline showing speech, silence, and music/noise regions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {
                        "type": "string",
                        "description": "The video ID",
                    },
                },
                "required": ["video_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_transcript",
            "description": "Search the transcript for a word or phrase and return matching timestamps.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {
                        "type": "string",
                        "description": "The video ID",
                    },
                    "query": {
                        "type": "string",
                        "description": "The word or phrase to search for",
                    },
                },
                "required": ["video_id", "query"],
            },
        },
    },
]
