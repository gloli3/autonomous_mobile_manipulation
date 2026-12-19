import cv2
import numpy as np
import pytest
from hsv_candidate_node import Settings, hsv_candidates, choose_candidate, annotate

# Idealized calibrated 640x360 pinhole camera, 0.30m above floor,
# tilted down 35deg. Synthetic pixels, not a physical wrist camera test.
W,H=640,360
FX=FY=400.
CX,CY=320.,180.
PITCH=np.deg2rad(35)
R0=np.array([[0,0,1],[-1,0,0],[0,-1,0]],float)
R=np.array([[np.cos(PITCH),0,np.sin(PITCH)],[0,1,0],[-np.sin(PITCH),0,np.cos(PITCH)]])@R0
O=np.array([0.,0.,.30])
Z=.05
LOW=[27,30,110]; HIGH=[37,100,255]
COLOR=tuple(int(x) for x in cv2.cvtColor(np.array([[[32,70,220]]],np.uint8),cv2.COLOR_HSV2BGR)[0,0])

def ray(u,v):
    d=np.array([(u-CX)/FX,(v-CY)/FY,1.]);return d/np.linalg.norm(d)

def img():return np.zeros((H,W,3),np.uint8)

def rect(im,x1,y1,x2,y2,color=COLOR):
    cv2.rectangle(im,(x1,y1),(x2,y2),color,-1)

def analyze(im,settings=Settings(),rotation=R,origin=O):
    settings.validate()
    mask,cs=hsv_candidates(im,LOW,HIGH,settings)
    best=choose_candidate(cs,origin,rotation,Z,ray,settings)
    return mask,cs,best

def test_largest_door_fails_radius_smaller_target_wins():
    im=img();rect(im,0,0,230,45);rect(im,300,160,340,200)
    # Place plane-facing target in center. Door centroid is a shallow but downward ray.
    s=Settings(max_range_m=0.65,max_area_fraction=0.)
    _,cs,best=analyze(im,s)
    assert len(cs)==2 and best is not None
    largest=max(cs,key=lambda c:c.area)
    assert largest is not best and largest.rejection=='outside radius'
    assert best.center==pytest.approx((320,180))
    assert best.hit==pytest.approx([.25/np.tan(PITCH),0.,Z])

def test_large_wall_area_and_small_speck_rejected():
    im=img();rect(im,0,0,250,359);rect(im,300,160,340,200);rect(im,500,200,504,204)
    _,cs,best=analyze(im,Settings(max_area_fraction=.30,morphology_kernel=1))
    assert best.center==pytest.approx((320,180))
    assert {c.rejection for c in cs}=={'large area','small area',''}

def test_upward_ray_rejected_then_smaller_blob_selected():
    im=img();rect(im,50,5,210,45);rect(im,300,250,340,290)
    a=np.deg2rad(10);rot=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])@R0
    _,cs,best=analyze(im,Settings(max_range_m=2.5),rotation=rot)
    assert best is not None
    assert any(c.rejection=='ray away from plane' for c in cs)

def test_parallel_ray_rejected():
    im=img();rect(im,300,160,340,200)
    _,cs,best=analyze(im,rotation=R0)
    assert best is None and cs[0].rejection=='parallel/invalid ray'

def test_no_color_no_candidate():
    _,cs,best=analyze(img());assert cs==[] and best is None

def test_all_outside_radius_no_selection():
    im=img();rect(im,300,160,340,200)
    _,cs,best=analyze(im,Settings(max_range_m=.1));assert best is None and cs[0].rejection=='outside radius'

def test_irregular_target_not_forced_to_be_round():
    im=img();pts=np.array([[300,165],[335,160],[353,188],[343,207],[306,202],[293,190]])
    cv2.fillPoly(im,[pts],COLOR)
    _,cs,best=analyze(im);assert best is not None
    assert annotate(im,cs,best).shape==im.shape

def test_metric_gate_rejects_big_near_blob():
    im=img();rect(im,100,130,280,225);rect(im,345,165,375,195)
    _,cs,best=analyze(im,Settings(max_span_m=.10))
    assert best is not None and best.center==pytest.approx((360,180))
    assert any(c.rejection=='metric size large' for c in cs)
    assert best.span_m<.10

def test_expected_span_ranks_by_size_not_area():
    im=img();rect(im,150,160,210,200);rect(im,345,165,375,195)
    _,cs,best=analyze(im,Settings(expected_span_m=.033))
    assert best is not None and best.center==pytest.approx((360,180))

def test_truncated_candidate_falls_through():
    im=img();rect(im,0,100,150,200);rect(im,300,160,340,200)
    _,cs,best=analyze(im,Settings(reject_truncated=True))
    assert best is not None and any(c.rejection=='image border' for c in cs)

def test_hue_wrap_for_red_targets():
    im=img();rect(im,300,160,340,200,(0,0,255))
    mask,cs=hsv_candidates(im,[170,100,100],[10,255,255],Settings())
    assert len(cs)==1 and not cs[0].rejection

def test_configuration_validation():
    with pytest.raises(ValueError):Settings(morphology_kernel=2).validate()
    with pytest.raises(ValueError):Settings(min_range_m=3.,max_range_m=2.).validate()


def test_ros_adapter_preserves_block_tf_and_rejects_missing_tf(monkeypatch):
    """Exercise callback wiring with ROS stubs; not a real ROS/hardware test."""
    import sys
    import types
    from types import SimpleNamespace as NS
    from hsv_candidate_node import make_node_class

    class TransformException(Exception):
        pass

    class Buffer:
        available = True
        def lookup_transform(self, *args):
            if not self.available:
                raise TransformException()
            return NS(transform=NS(translation=NS(x=O[0], y=O[1], z=O[2]),
                                   rotation=NS(x=0, y=0, z=0, w=1)))

    class Publisher:
        def __init__(self): self.sent = []
        def publish(self, msg): self.sent.append(msg)

    class Base:
        def __init__(self):
            self.min_area = 50; self.reject_truncated = False; self.margin = 5
            self.max_range = 2.5; self.block_height = 2*Z; self.target_frame = 'base_footprint'
            self.block_frame = 'block'; self.K = np.diag([FX,FY,1]); self.publish_debug = True
            self.hsv_lower = LOW; self.hsv_upper = HIGH; self.params = {}; self.tf_buffer = Buffer()
            self.bridge = NS(imgmsg_to_cv2=lambda msg, **kwargs: msg.data,
                             cv2_to_imgmsg=lambda arr, enc: NS(data=arr, encoding=enc))
            self.tf_broadcaster = NS(sent=[])
            self.tf_broadcaster.sendTransform = self.tf_broadcaster.sent.append
            self.debug_pub = Publisher()
        def declare_parameter(self, name, value): self.params[name] = value
        def get_parameter(self, name): return NS(value=self.params[name])
        def create_publisher(self, *args): return Publisher()
        def pixel_to_camera_ray(self, u,v): return ray(u,v)
        def get_logger(self): return NS(info=lambda *a,**k:None,warn=lambda *a,**k:None)

    def tf_msg():
        return NS(header=NS(stamp=None,frame_id=''),child_frame_id='',
            transform=NS(translation=NS(x=0.,y=0.,z=0.),rotation=NS(w=1.)))

    fake_modules = {
        'block_perception':{},
        'block_perception.block_pose_node':dict(BlockPoseNode=Base,quat_to_rot=lambda *args:R),
        'geometry_msgs':{}, 'geometry_msgs.msg':dict(TransformStamped=tf_msg),
        'sensor_msgs':{}, 'sensor_msgs.msg':dict(Image=object),
        'rclpy':{}, 'rclpy.time':dict(Time=type('Time',(),{'from_msg':staticmethod(lambda x:x)})),
        'tf2_ros':dict(TransformException=TransformException),
    }
    for name, attrs in fake_modules.items():
        mod=types.ModuleType(name);mod.__dict__.update(attrs);monkeypatch.setitem(sys.modules,name,mod)
    node=make_node_class()()
    im=img();rect(im,300,160,340,200)
    msg=NS(header=NS(stamp=123,frame_id='wrist_camera_optical_frame'),data=im)
    node.image_callback(msg)
    assert len(node.tf_broadcaster.sent)==1
    output=node.tf_broadcaster.sent[0]
    assert output.header.stamp==123 and output.header.frame_id==msg.header.frame_id and output.child_frame_id=='block'
    t=output.transform.translation
    assert np.array([t.x,t.y,t.z])==pytest.approx(R.T@(np.array([.25/np.tan(PITCH),0.,Z])-O))
    assert node.debug_pub.sent[-1].data.shape==im.shape and node.mask_pub.sent[-1].encoding=='mono8'
    node.tf_buffer.available=False
    node.image_callback(msg)
    assert len(node.tf_broadcaster.sent)==1
