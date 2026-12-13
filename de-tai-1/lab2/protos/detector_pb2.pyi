from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class FrameStatus(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    FRAME_OK: _ClassVar[FrameStatus]
    FRAME_INVALID: _ClassVar[FrameStatus]
FRAME_OK: FrameStatus
FRAME_INVALID: FrameStatus

class FrameRequest(_message.Message):
    __slots__ = ("image", "camera_id", "frame_id", "timestamp_ms", "conf_threshold")
    IMAGE_FIELD_NUMBER: _ClassVar[int]
    CAMERA_ID_FIELD_NUMBER: _ClassVar[int]
    FRAME_ID_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_MS_FIELD_NUMBER: _ClassVar[int]
    CONF_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    image: bytes
    camera_id: str
    frame_id: int
    timestamp_ms: int
    conf_threshold: float
    def __init__(self, image: _Optional[bytes] = ..., camera_id: _Optional[str] = ..., frame_id: _Optional[int] = ..., timestamp_ms: _Optional[int] = ..., conf_threshold: _Optional[float] = ...) -> None: ...

class BatchRequest(_message.Message):
    __slots__ = ("frames", "batch_id", "conf_threshold")
    FRAMES_FIELD_NUMBER: _ClassVar[int]
    BATCH_ID_FIELD_NUMBER: _ClassVar[int]
    CONF_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    frames: _containers.RepeatedCompositeFieldContainer[FrameRequest]
    batch_id: str
    conf_threshold: float
    def __init__(self, frames: _Optional[_Iterable[_Union[FrameRequest, _Mapping]]] = ..., batch_id: _Optional[str] = ..., conf_threshold: _Optional[float] = ...) -> None: ...

class BoundingBox(_message.Message):
    __slots__ = ("x1", "y1", "x2", "y2")
    X1_FIELD_NUMBER: _ClassVar[int]
    Y1_FIELD_NUMBER: _ClassVar[int]
    X2_FIELD_NUMBER: _ClassVar[int]
    Y2_FIELD_NUMBER: _ClassVar[int]
    x1: float
    y1: float
    x2: float
    y2: float
    def __init__(self, x1: _Optional[float] = ..., y1: _Optional[float] = ..., x2: _Optional[float] = ..., y2: _Optional[float] = ...) -> None: ...

class Detection(_message.Message):
    __slots__ = ("class_id", "class_name", "confidence", "box")
    CLASS_ID_FIELD_NUMBER: _ClassVar[int]
    CLASS_NAME_FIELD_NUMBER: _ClassVar[int]
    CONFIDENCE_FIELD_NUMBER: _ClassVar[int]
    BOX_FIELD_NUMBER: _ClassVar[int]
    class_id: int
    class_name: str
    confidence: float
    box: BoundingBox
    def __init__(self, class_id: _Optional[int] = ..., class_name: _Optional[str] = ..., confidence: _Optional[float] = ..., box: _Optional[_Union[BoundingBox, _Mapping]] = ...) -> None: ...

class DetectionResponse(_message.Message):
    __slots__ = ("camera_id", "frame_id", "timestamp_ms", "detections", "image_width", "image_height", "inference_ms", "model_version")
    CAMERA_ID_FIELD_NUMBER: _ClassVar[int]
    FRAME_ID_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_MS_FIELD_NUMBER: _ClassVar[int]
    DETECTIONS_FIELD_NUMBER: _ClassVar[int]
    IMAGE_WIDTH_FIELD_NUMBER: _ClassVar[int]
    IMAGE_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    INFERENCE_MS_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    camera_id: str
    frame_id: int
    timestamp_ms: int
    detections: _containers.RepeatedCompositeFieldContainer[Detection]
    image_width: int
    image_height: int
    inference_ms: float
    model_version: str
    def __init__(self, camera_id: _Optional[str] = ..., frame_id: _Optional[int] = ..., timestamp_ms: _Optional[int] = ..., detections: _Optional[_Iterable[_Union[Detection, _Mapping]]] = ..., image_width: _Optional[int] = ..., image_height: _Optional[int] = ..., inference_ms: _Optional[float] = ..., model_version: _Optional[str] = ...) -> None: ...

class FrameResult(_message.Message):
    __slots__ = ("camera_id", "frame_id", "timestamp_ms", "status", "error", "detections", "image_width", "image_height")
    CAMERA_ID_FIELD_NUMBER: _ClassVar[int]
    FRAME_ID_FIELD_NUMBER: _ClassVar[int]
    TIMESTAMP_MS_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    DETECTIONS_FIELD_NUMBER: _ClassVar[int]
    IMAGE_WIDTH_FIELD_NUMBER: _ClassVar[int]
    IMAGE_HEIGHT_FIELD_NUMBER: _ClassVar[int]
    camera_id: str
    frame_id: int
    timestamp_ms: int
    status: FrameStatus
    error: str
    detections: _containers.RepeatedCompositeFieldContainer[Detection]
    image_width: int
    image_height: int
    def __init__(self, camera_id: _Optional[str] = ..., frame_id: _Optional[int] = ..., timestamp_ms: _Optional[int] = ..., status: _Optional[_Union[FrameStatus, str]] = ..., error: _Optional[str] = ..., detections: _Optional[_Iterable[_Union[Detection, _Mapping]]] = ..., image_width: _Optional[int] = ..., image_height: _Optional[int] = ...) -> None: ...

class BatchResponse(_message.Message):
    __slots__ = ("batch_id", "results", "batch_size", "inference_ms", "preprocess_ms", "model_version")
    BATCH_ID_FIELD_NUMBER: _ClassVar[int]
    RESULTS_FIELD_NUMBER: _ClassVar[int]
    BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    INFERENCE_MS_FIELD_NUMBER: _ClassVar[int]
    PREPROCESS_MS_FIELD_NUMBER: _ClassVar[int]
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    batch_id: str
    results: _containers.RepeatedCompositeFieldContainer[FrameResult]
    batch_size: int
    inference_ms: float
    preprocess_ms: float
    model_version: str
    def __init__(self, batch_id: _Optional[str] = ..., results: _Optional[_Iterable[_Union[FrameResult, _Mapping]]] = ..., batch_size: _Optional[int] = ..., inference_ms: _Optional[float] = ..., preprocess_ms: _Optional[float] = ..., model_version: _Optional[str] = ...) -> None: ...

class ModelInfoRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ModelInfo(_message.Message):
    __slots__ = ("model_version", "class_names", "input_size", "default_conf_threshold", "device", "runtime", "precision", "max_batch_size", "weights_path")
    MODEL_VERSION_FIELD_NUMBER: _ClassVar[int]
    CLASS_NAMES_FIELD_NUMBER: _ClassVar[int]
    INPUT_SIZE_FIELD_NUMBER: _ClassVar[int]
    DEFAULT_CONF_THRESHOLD_FIELD_NUMBER: _ClassVar[int]
    DEVICE_FIELD_NUMBER: _ClassVar[int]
    RUNTIME_FIELD_NUMBER: _ClassVar[int]
    PRECISION_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_SIZE_FIELD_NUMBER: _ClassVar[int]
    WEIGHTS_PATH_FIELD_NUMBER: _ClassVar[int]
    model_version: str
    class_names: _containers.RepeatedScalarFieldContainer[str]
    input_size: int
    default_conf_threshold: float
    device: str
    runtime: str
    precision: str
    max_batch_size: int
    weights_path: str
    def __init__(self, model_version: _Optional[str] = ..., class_names: _Optional[_Iterable[str]] = ..., input_size: _Optional[int] = ..., default_conf_threshold: _Optional[float] = ..., device: _Optional[str] = ..., runtime: _Optional[str] = ..., precision: _Optional[str] = ..., max_batch_size: _Optional[int] = ..., weights_path: _Optional[str] = ...) -> None: ...
