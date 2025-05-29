from simuleval.utils import entrypoint
from inference.speech_segmentation.vad_segmenter import VADSegmenter
from inference.agents.cascade_conv_agent import CascadeConvAgent


@entrypoint
class CascadeAgentWitFixedLengthSegmenter(CascadeConvAgent):
    """
    WhisperAgent that uses FixedLengthSegmenter to segment the speech
    """
    def __init__(self, args):
        super().__init__(args, VADSegmenter(args))

    @staticmethod
    def add_args(parser):
        """
        Add arguments to the parser
        """
        VADSegmenter.add_args(parser)
        CascadeConvAgent.add_args(parser)