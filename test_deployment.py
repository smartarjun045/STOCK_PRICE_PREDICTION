#!/usr/bin/env python3
"""
Test script to verify the Vercel deployment
"""
import requests
import json

BASE_URL = "https://stock-n2h5a39o8-spectreteju4-7111s-projects.vercel.app"

def test_health_endpoint():
    """Test the health check endpoint"""
    try:
        response = requests.get(f"{BASE_URL}/api/health", timeout=10)
        print(f"Health Check Status: {response.status_code}")
        if response.status_code == 200:
            print(f"Response: {response.json()}")
        else:
            print(f"Error Response: {response.text}")
        return response.status_code == 200
    except requests.RequestException as e:
        print(f"Error testing health endpoint: {e}")
        return False

def test_root_endpoint():
    """Test the root endpoint"""
    try:
        response = requests.get(BASE_URL, timeout=10, allow_redirects=True)
        print(f"Root Endpoint Status: {response.status_code}")
        print(f"Final URL: {response.url}")
        if response.status_code == 200:
            print("Root endpoint is accessible")
        return response.status_code == 200
    except requests.RequestException as e:
        print(f"Error testing root endpoint: {e}")
        return False

def main():
    """Run all tests"""
    print("Testing Vercel deployment...")
    print("=" * 50)
    
    # Test root endpoint
    print("1. Testing root endpoint...")
    root_success = test_root_endpoint()
    
    print("\n2. Testing health check endpoint...")
    health_success = test_health_endpoint()
    
    print("\n" + "=" * 50)
    print("Summary:")
    print(f"Root endpoint: {'✅ PASS' if root_success else '❌ FAIL'}")
    print(f"Health endpoint: {'✅ PASS' if health_success else '❌ FAIL'}")
    
    if root_success or health_success:
        print("\n🎉 Deployment is working! Visit the URL in your browser:")
        print(f"   {BASE_URL}")
    else:
        print("\n❌ There may be issues with the deployment.")

if __name__ == "__main__":
    main()