import sys
import os
import pytest

# Add the build directory to the path so we can import the _cpp_real module
# Assume the script is run from the root directory or tests directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
build_dir = os.path.join(project_root, 'cpp', 'build')
sys.path.append(build_dir)

try:
    import _cpp_real
except ImportError as e:
    pytest.skip(f"Could not import _cpp_real, skipping tests. Did you build it? Error: {e}", allow_module_level=True)

def test_lr_seal():
    server = _cpp_real.LRSealWrapper()
    features = [1.5, 2.5, 3.5, 4.5]
    weights = [0.1, 0.2, 0.3, 0.4]
    bias = 1.0
    expected = 4.5
    
    enc_features = server.encrypt(features)
    enc_result = server.predict(enc_features, weights, bias)
    result = server.decrypt(enc_result)
    assert len(result) > 0
    assert abs(result[0] - expected) < 0.001

def test_lr_helib():
    server = _cpp_real.LRHelibWrapper()
    features = [1.5, 2.5, 3.5, 4.5]
    weights = [0.1, 0.2, 0.3, 0.4]
    bias = 1.0
    expected = 4.5
    
    enc_features = server.encrypt(features)
    enc_result = server.predict(enc_features, weights, bias)
    result = server.decrypt(enc_result)
    assert len(result) > 0
    assert abs(result[0] - expected) < 0.001

def create_tree():
    """
    Creates a simple depth 2 tree for testing:
         >0 (feat 0)
        /   \
    =-1(feat1) =1(feat1)
      /  \       /  \
     L0  L1     L2  L3
    """
    tree = [
        _cpp_real.TreeNode.GreaterThan(0, 0.0, 1, 2),
        _cpp_real.TreeNode.EqualTo(1, -1.0, 3, 4),
        _cpp_real.TreeNode.EqualTo(1, 1.0, 5, 6),
        _cpp_real.TreeNode.Leaf(0),
        _cpp_real.TreeNode.Leaf(1),
        _cpp_real.TreeNode.Leaf(2),
        _cpp_real.TreeNode.Leaf(3)
    ]
    return tree

def test_dt_seal():
    tree = create_tree()
    server = _cpp_real.DTSealWrapper(tree)
    
    # One-hot encoded leaf classes (4 leaves)
    leaf_classes = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ]
    
    # Test path going to Leaf 3 (Right, Right -> 1.0, 1.0)
    features = [1.0, 1.0]
    enc_features = server.encrypt(features)
    enc_result = server.predict(enc_features, leaf_classes)
    result = server.decrypt(enc_result, len(leaf_classes[0]))
    
    assert len(result) == 4
    # The highest probability should be at index 3
    predicted_class = result.index(max(result))
    assert predicted_class == 3

def test_dt_helib():
    tree = create_tree()
    server = _cpp_real.DTHelibWrapper(tree)
    
    leaf_classes = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ]
    
    # Test path going to Leaf 1 (Left, True -> -1.0, -1.0)
    features = [-1.0, -1.0]
    enc_features = server.encrypt(features)
    enc_result = server.predict(enc_features, leaf_classes)
    result = server.decrypt(enc_result, len(leaf_classes[0]))
    
    assert len(result) == 4
    predicted_class = result.index(max(result))
    assert predicted_class == 1

def create_boolean_tree():
    tree = [
        _cpp_real.TreeNode.GreaterThan(0, 100.0, 1, 2),
        _cpp_real.TreeNode.EqualTo(1, 50.0, 3, 4),
        _cpp_real.TreeNode.EqualTo(1, 200.0, 5, 6),
        _cpp_real.TreeNode.Leaf(0),
        _cpp_real.TreeNode.Leaf(1),
        _cpp_real.TreeNode.Leaf(2),
        _cpp_real.TreeNode.Leaf(3)
    ]
    return tree

def test_dt_helib_boolean():
    tree = create_boolean_tree()
    server = _cpp_real.DTHelibBooleanWrapper(tree)
    
    leaf_classes = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ]
    
    # Test path going to Leaf 3 (Right, Right -> 150.0, 200.0)
    features = [150.0, 200.0]
    enc_features = server.encrypt(features)
    enc_result = server.predict(enc_features, leaf_classes)
    result = server.decrypt(enc_result, len(leaf_classes[0]))
    
    assert len(result) == 4
    predicted_class = result.index(max(result))
    assert predicted_class == 3

def test_dt_tfhe():
    tree = create_boolean_tree()
    server = _cpp_real.DTTFHEWrapper(tree, 8)
    
    leaf_classes = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ]
    
    # Test path going to Leaf 3 (Right, Right -> 150.0, 200.0)
    features = [150.0, 200.0]
    enc_features = server.encrypt(features)
    enc_result = server.predict(enc_features, leaf_classes)
    result = server.decrypt(enc_result, len(leaf_classes[0]))
    
    assert len(result) == 4
    predicted_class = result.index(max(result))
    assert predicted_class == 3
